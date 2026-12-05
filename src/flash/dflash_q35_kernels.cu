// Compile the shared DFlash kernels for Q35 without exporting the 27B symbols.
#define QE_DFLASH_Q35_KERNELS 1
#include "../kernels/dflash.cu"
#undef QE_DFLASH_Q35_KERNELS
