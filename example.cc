#include <stdio.h>

#include "zmij.h"

int main() {
  char buf[zmij::double_buffer_size + 1];
  auto result = zmij::write(buf, sizeof(buf), 5.0507837461e-27);
  *result.out = '\0';
  puts(buf);
}
