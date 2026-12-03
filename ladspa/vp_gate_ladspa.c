#define _POSIX_C_SOURCE 200809L
#include <fcntl.h>
#include <ladspa.h>
#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define VP_UNIQUE_ID 7843901UL
#define VP_SHM_NAME "/voiceprint_gate_v1"
#define VP_MAGIC 0x56504754U
#define VP_VERSION 1U
#define VP_RING_SIZE 131072U
#define VP_RING_MASK (VP_RING_SIZE - 1U)
#define VP_DELAY_SIZE 32768U
#define VP_DELAY_MASK (VP_DELAY_SIZE - 1U)
#define VP_HEARTBEAT_TIMEOUT_MS 1500ULL
#define VP_CLOSED_GAIN 0.0001f /* -80 dB */

enum {
    PORT_AUDIO_IN = 0,
    PORT_AUDIO_OUT = 1,
    PORT_LOOKAHEAD_MS = 2,
    PORT_ENABLED = 3,
    PORT_COUNT = 4
};

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t sample_rate;
    uint32_t ring_size;
    _Atomic uint64_t write_pos;
    _Atomic uint64_t daemon_heartbeat_ms;
    _Atomic uint32_t gate_mode;
    _Atomic uint32_t gate_open;
    _Atomic float last_vad;
    _Atomic float last_sim;
    _Atomic float last_f0;
    uint32_t reserved[5];
    float ring[VP_RING_SIZE];
} vp_shm_t;

typedef struct {
    uint32_t sample_rate;
    const LADSPA_Data *in;
    LADSPA_Data *out;
    const LADSPA_Data *lookahead_ms;
    const LADSPA_Data *enabled;

    vp_shm_t *shm;
    int shm_fd;

    float delay_buf[VP_DELAY_SIZE];
    uint32_t delay_write;
    float current_gain;
    uint64_t local_write_pos;
} vp_instance_t;

static uint64_t monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

static LADSPA_Handle vp_instantiate(const LADSPA_Descriptor *desc, unsigned long sample_rate) {
    (void)desc;
    vp_instance_t *inst = (vp_instance_t *)calloc(1, sizeof(vp_instance_t));
    if (!inst) {
        return NULL;
    }
    inst->sample_rate = (sample_rate > 0) ? (uint32_t)sample_rate : 48000U;
    inst->current_gain = 1.0f;
    inst->shm_fd = -1;

    int fd = shm_open(VP_SHM_NAME, O_CREAT | O_RDWR, 0600);
    if (fd >= 0) {
        struct stat st;
        int need_init = 0;
        if (fstat(fd, &st) == 0 && (size_t)st.st_size < sizeof(vp_shm_t)) {
            if (ftruncate(fd, (off_t)sizeof(vp_shm_t)) == 0) {
                need_init = 1;
            }
        }
        void *ptr = mmap(NULL, sizeof(vp_shm_t), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (ptr != MAP_FAILED) {
            inst->shm = (vp_shm_t *)ptr;
            inst->shm_fd = fd;
            if (need_init || inst->shm->magic != VP_MAGIC || inst->shm->version != VP_VERSION) {
                memset(inst->shm, 0, sizeof(vp_shm_t));
                inst->shm->magic = VP_MAGIC;
                inst->shm->version = VP_VERSION;
                inst->shm->sample_rate = inst->sample_rate;
                inst->shm->ring_size = VP_RING_SIZE;
                atomic_store_explicit(&inst->shm->gate_mode, 0U, memory_order_relaxed);
                atomic_store_explicit(&inst->shm->gate_open, 1U, memory_order_relaxed);
                atomic_store_explicit(&inst->shm->write_pos, 0ULL, memory_order_release);
            } else {
                inst->shm->sample_rate = inst->sample_rate;
                inst->local_write_pos = atomic_load_explicit(&inst->shm->write_pos, memory_order_relaxed);
            }
        } else {
            close(fd);
        }
    }
    return (LADSPA_Handle)inst;
}

static void vp_connect_port(LADSPA_Handle handle, unsigned long port, LADSPA_Data *data) {
    vp_instance_t *inst = (vp_instance_t *)handle;
    switch (port) {
        case PORT_AUDIO_IN:
            inst->in = data;
            break;
        case PORT_AUDIO_OUT:
            inst->out = data;
            break;
        case PORT_LOOKAHEAD_MS:
            inst->lookahead_ms = data;
            break;
        case PORT_ENABLED:
            inst->enabled = data;
            break;
        default:
            break;
    }
}

static void vp_activate(LADSPA_Handle handle) {
    vp_instance_t *inst = (vp_instance_t *)handle;
    memset(inst->delay_buf, 0, sizeof(inst->delay_buf));
    inst->delay_write = 0;
    inst->current_gain = 1.0f;
}

static void vp_run(LADSPA_Handle handle, unsigned long sample_count) {
    vp_instance_t *inst = (vp_instance_t *)handle;
    if (!inst->in || !inst->out || sample_count == 0) {
        return;
    }

    const float sr = (float)inst->sample_rate;
    const float look_ms = inst->lookahead_ms ? *inst->lookahead_ms : 240.0f;
    float clamped_ms = look_ms;
    if (clamped_ms < 0.0f) clamped_ms = 0.0f;
    if (clamped_ms > 500.0f) clamped_ms = 500.0f;

    uint32_t delay_samples = (uint32_t)(clamped_ms * sr * 0.001f + 0.5f);
    if (delay_samples >= VP_DELAY_SIZE) {
        delay_samples = VP_DELAY_SIZE - 1U;
    }

    const int ctrl_enabled = (!inst->enabled || *inst->enabled >= 0.5f);
    int active = 0;
    uint32_t gate_open = 1U;

    if (inst->shm) {
        uint64_t wp = inst->local_write_pos;
        for (unsigned long i = 0; i < sample_count; i++) {
            inst->shm->ring[(wp + i) & VP_RING_MASK] = inst->in[i];
        }
        wp += sample_count;
        inst->local_write_pos = wp;
        atomic_store_explicit(&inst->shm->write_pos, wp, memory_order_release);

        if (ctrl_enabled) {
            const uint32_t mode = atomic_load_explicit(&inst->shm->gate_mode, memory_order_acquire);
            if (mode == 1U) {
                const uint64_t hb = atomic_load_explicit(&inst->shm->daemon_heartbeat_ms, memory_order_acquire);
                const uint64_t now = monotonic_ms();
                if (now >= hb && (now - hb) < VP_HEARTBEAT_TIMEOUT_MS) {
                    active = 1;
                    gate_open = atomic_load_explicit(&inst->shm->gate_open, memory_order_acquire);
                }
            }
        }
    }

    const float fade_in_step = 1.0f / (0.012f * sr);
    const float fade_out_step = 1.0f / (0.035f * sr);
    const float target_gain = active ? (gate_open ? 1.0f : VP_CLOSED_GAIN) : 1.0f;
    float g = inst->current_gain;

    for (unsigned long i = 0; i < sample_count; i++) {
        const float x = inst->in[i];
        inst->delay_buf[inst->delay_write & VP_DELAY_MASK] = x;

        float out_sample;
        if (active) {
            const uint32_t ridx = (inst->delay_write - delay_samples) & VP_DELAY_MASK;
            const float delayed = inst->delay_buf[ridx];
            if (g < target_gain) {
                g += fade_in_step;
                if (g > target_gain) g = target_gain;
            } else if (g > target_gain) {
                g -= fade_out_step;
                if (g < target_gain) g = target_gain;
            }
            out_sample = delayed * g;
        } else {
            g = 1.0f;
            out_sample = x;
        }

        inst->out[i] = out_sample;
        inst->delay_write = (inst->delay_write + 1U) & VP_DELAY_MASK;
    }
    inst->current_gain = g;
}

static void vp_cleanup(LADSPA_Handle handle) {
    vp_instance_t *inst = (vp_instance_t *)handle;
    if (inst->shm && inst->shm != MAP_FAILED) {
        munmap(inst->shm, sizeof(vp_shm_t));
    }
    if (inst->shm_fd >= 0) {
        close(inst->shm_fd);
    }
    free(inst);
}

static LADSPA_PortDescriptor g_port_descriptors[PORT_COUNT] = {
    LADSPA_PORT_INPUT | LADSPA_PORT_AUDIO,
    LADSPA_PORT_OUTPUT | LADSPA_PORT_AUDIO,
    LADSPA_PORT_INPUT | LADSPA_PORT_CONTROL,
    LADSPA_PORT_INPUT | LADSPA_PORT_CONTROL,
};

static const char *g_port_names[PORT_COUNT] = {
    "Audio In",
    "Audio Out",
    "Lookahead (ms)",
    "Enabled",
};

static LADSPA_PortRangeHint g_port_hints[PORT_COUNT] = {
    {0, 0.0f, 0.0f},
    {0, 0.0f, 0.0f},
    {LADSPA_HINT_BOUNDED_BELOW | LADSPA_HINT_BOUNDED_ABOVE | LADSPA_HINT_DEFAULT_MIDDLE, 0.0f, 500.0f},
    {LADSPA_HINT_TOGGLED | LADSPA_HINT_DEFAULT_1, 0.0f, 1.0f},
};

static LADSPA_Descriptor g_descriptor = {
    .UniqueID = VP_UNIQUE_ID,
    .Label = "vp_gate_mono",
    .Properties = LADSPA_PROPERTY_HARD_RT_CAPABLE,
    .Name = "Voiceprint Lookahead Gate Mono",
    .Maker = "Antigravity Audio",
    .Copyright = "MIT",
    .PortCount = PORT_COUNT,
    .PortDescriptors = g_port_descriptors,
    .PortNames = g_port_names,
    .PortRangeHints = g_port_hints,
    .ImplementationData = NULL,
    .instantiate = vp_instantiate,
    .connect_port = vp_connect_port,
    .activate = vp_activate,
    .run = vp_run,
    .run_adding = NULL,
    .set_run_adding_gain = NULL,
    .deactivate = NULL,
    .cleanup = vp_cleanup,
};

const LADSPA_Descriptor *ladspa_descriptor(unsigned long index) {
    return (index == 0) ? &g_descriptor : NULL;
}
