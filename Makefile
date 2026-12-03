CC      ?= gcc
CFLAGS  ?= -O3 -Wall -Wextra -Werror -fPIC
LDFLAGS ?= -shared
LIBS    ?= -lm

TARGET  := libvp_gate_ladspa.so
SRC     := ladspa/vp_gate_ladspa.c

.PHONY: all clean install

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $< $(LIBS)

clean:
	rm -f $(TARGET)

install: $(TARGET)
	install -Dm755 $(TARGET) "$(HOME)/.local/lib/ladspa/$(TARGET)"
