#![no_std]
#![feature(abi_ptx)]
#![feature(asm_experimental_arch)]

use core::arch::asm;
use core::panic::PanicInfo;

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {}
}

//hämta värde på tråd index från PTX register
#[inline(always)]
unsafe fn thread_idx_x() -> u32 {
    let tid: u32;
    asm!("mov.u32 {}, %tid.x;", out(reg32) tid);
    tid
}

//hämta värde på block index från PTX register
#[inline(always)]
unsafe fn block_idx_x() -> u32 {
    let ctaid: u32;
    asm!("mov.u32 {}, %ctaid.x;", out(reg32) ctaid);
    ctaid
}

//hämta antal trådar i blocket från PTX register
#[inline(always)]
unsafe fn block_dim_x() -> u32 {
    let ntid: u32;
    asm!("mov.u32 {}, %ntid.x;", out(reg32) ntid);
    ntid
}
// ta emot data från host programmet
#[no_mangle]
pub unsafe extern "ptx-kernel" fn vec_add_kernel(
    första_array_ptr: *const f32,
    andra_array_ptr: *const f32,
    resultat_array_ptr: *mut f32,
    antal_element: i32,
) {
    // räkna ut thread index = block id + tråd id * block dimension
    let globalt_tråd_index = (thread_idx_x() as i32) + (block_idx_x() as i32) * (block_dim_x() as i32);

    if globalt_tråd_index < antal_element {
        let värde_från_första = *första_array_ptr.add(globalt_tråd_index as usize);
        let värde_från_andra = *andra_array_ptr.add(globalt_tråd_index as usize);
        *resultat_array_ptr.add(globalt_tråd_index as usize) = värde_från_första + värde_från_andra;
    }
}
