# GPU kod (lib.rs)

## Funktioner: thread_idx_x, block_idx_x och block_dim_x

Hämtar hårdvaruppgifter från GPU:n genom hårdvaruregistret via PTX assembly funktioner. Vi hämtar specifikt:

* Trådnummer (thread index)
* Blocknr (block index)
* Hur många trådar som finns i blocket (block dimension)


## Funktion: vec_add_kernel

Kernel-funktionen som körs på GPU:n:

1. **Tar emot parametrar:** Tar emot pekare med minnesaddresser i VRAM och `n` (arrayens storlek från run_vec_add som är a.len())
2. **Räknar ut globalt index:** `tid = thread_idx_x() + block_idx_x() * block_dim_x()`
3. **Bounds-check:** Om `tid < n` (inom arrayens gränser):
   - Läser värden från GPU-minnet: `ai = A[tid]`, `bi = B[tid]`
   - Adderar: `ai + bi`
   - Skriver resultat till GPU-minnet: `C[tid] = ai + bi`
4. Annars gör tråden ingenting (för att undvika att läsa utanför arrayen)

Alla trådar kör detta parallellt samtidigt!

---

# Host kod (main.rs)

## Funktion: run_vec_add

Koordinerar vektor addition på GPU:n:

1. **Kopiera data från RAM till GPU:** `DeviceBuffer::from_slice()` kopierar `första_array` och `andra_array` till VRAM
2. **Allokera resultat-buffer:** `DeviceBuffer::zeroed()` skapar `gpu_buffer_resultat` i VRAM
3. **Beräkna grid/block-konfiguration:**
   - `block_size = 256` trådar per block
   - `grid_size = (antal_element + 255) / 256` antal block
4. **Starta kernel:** `launch!` skickar pekare till GPU-minnet och `antal_element` till `vec_add_kernel`
5. **Synkronisera:** Väntar tills GPU:n är klar
6. **Kopiera resultat från GPU till CPU:** `copy_to()` hämtar `resultat_från_gpu` från VRAM till RAM

## Funktion: main

Huvudprogrammet som orkestrerar hela flödet:

1. **Sätt upp JSON-loggning:** Skapar `app.log` med debug-nivå
2. **Skapa data i CPU-RAM:** Skapar `första_talen` och `andra_talen` med 1024 element
3. **Ladda PTX-kernel:** `CudaRunner::new()` initierar CUDA och laddar kernel från .ptx-fil
4. **Kör vektor addition:** `run_vec_add()` utför beräkningen på GPU:n
5. **Verifiera resultat:** Loopar igenom alla element och kollar att `summa_resultat[i] == första_talen[i] + andra_talen[i]`
