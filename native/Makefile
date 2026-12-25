# Build portable native shared libraries for Neural Media Archive (NMA)
#   - build/libnms3.so  : Pure-C11 fixed-point Hi-Fi lossless audio engine (.nms v3)
#   - build/libnref3.so : Pure-integer W4A8 Dual-MoE 2x SR + RE2-Interlace engine

CC  ?= gcc
CXX ?= g++

CFLAGS   ?= -std=c11 -O3 -fPIC -Wall -Wextra -Wshadow -Wvla -pthread
CXXFLAGS ?= -std=c++17 -O3 -fPIC -Wall -Wextra -Wshadow -pthread

UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),aarch64)
  CXXFLAGS += -march=armv8.2-a+dotprod
endif

OUT := build

.PHONY: all clean

all: $(OUT)/libnms3.so $(OUT)/libnref3.so

$(OUT):
	mkdir -p $(OUT)

$(OUT)/libnms3.so: nms3/nms3_core.c nms3/nms3_core.h | $(OUT)
	$(CC) $(CFLAGS) -shared -Inms3 nms3/nms3_core.c -o $@ -lm -pthread

$(OUT)/libnref3.so: nref3/nref3_core.cpp nref3/nref3_core.h | $(OUT)
	$(CXX) $(CXXFLAGS) -shared -Inref3 nref3/nref3_core.cpp -o $@ -pthread

clean:
	rm -rf $(OUT)
