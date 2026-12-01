CC      = gcc
CFLAGS  = -std=c11 -Wall -Wextra -g -Iinclude -Isrc
SAN     = -fsanitize=address,undefined -fno-sanitize-recover=all

LIB_SOURCES = src/rand_state.c

rupert: $(LIB_SOURCES) src/main.c
	$(CC) $(CFLAGS) $(SAN) $(LIB_SOURCES) src/main.c -o build/rupert -lm

run-rupert: rupert
	./build/rupert
