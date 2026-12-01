#include "lib.h"
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

#define GRID_HEIGHT 40
#define GRID_WIDTH 80

int main(void) {
	//
	for (size_t i = 0; i < GRID_HEIGHT; i++) {
		for (size_t j = 0; j < GRID_WIDTH; j++) {
			printf("-");
		}
		printf("\n");
	}
	return EXIT_SUCCESS;
}
