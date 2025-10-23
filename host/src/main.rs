use anyhow::Result;
use cust::prelude::*;
use std::time::Instant;
use std::fs::OpenOptions;
use tracing::{info, error, debug};
use tracing_subscriber;

struct CudaRunner {
    _ctx: Context,   
    module: Module,  
    stream: Stream, 
}

impl CudaRunner {
    fn new(ptx_path: &str) -> Result<Self> {
        cust::init(cust::CudaFlags::empty())?;
        let device = Device::get_device(0)?;
        let ctx = Context::new(device)?;
        let ptx = std::fs::read_to_string(ptx_path)?;
        let module = Module::from_ptx(ptx, &[])?;
        let stream = Stream::new(StreamFlags::NON_BLOCKING, None)?;
        Ok(Self { _ctx: ctx, module, stream })
    }

    fn run_vec_add(&self, första_array: &Vec<f32>, andra_array: &Vec<f32>) -> Result<Vec<f32>> {
        let antal_element = första_array.len();
        assert_eq!(antal_element, andra_array.len());

        debug!(antal_element, "Börjar kopiera data till GPU");
        //kopiera data från ram till gpu
        let gpu_buffer_första = DeviceBuffer::from_slice(&första_array[..])?;
        let gpu_buffer_andra = DeviceBuffer::from_slice(&andra_array[..])?;
        let gpu_buffer_resultat = DeviceBuffer::<f32>::zeroed(antal_element)?;
        info!(antal_element, bytes = antal_element * 4 * 3, "Data kopierad till GPU-minne");

        let block_size = 256u32;
        let grid_size = ((antal_element as u32) + block_size - 1) / block_size;

        debug!(grid_size, block_size, total_threads = grid_size * block_size, "Kernel-konfiguration");

        let module = &self.module;
        let stream = &self.stream;

        unsafe {
            launch!(module.vec_add_kernel<<<grid_size, block_size, 0, stream>>>(
                gpu_buffer_första.as_device_ptr(),
                gpu_buffer_andra.as_device_ptr(),
                gpu_buffer_resultat.as_device_ptr(),
                antal_element as i32
            ))?;
        }

        debug!("Väntar på GPU-synkronisering");
        self.stream.synchronize()?;

        debug!("Kopierar resultat från GPU till CPU");
        let mut resultat_från_gpu = vec![0.0f32; antal_element];
        gpu_buffer_resultat.copy_to(&mut resultat_från_gpu[..])?;
        info!(antal_element, "Resultat kopierat från GPU");

        // Logga varje element som processades
        for i in 0..antal_element {
            debug!(
                index = i,
                input_a = första_array[i],
                input_b = andra_array[i],
                output = resultat_från_gpu[i],
                "Element processerat"
            );
        }

        Ok(resultat_från_gpu)
    }
}

fn main() -> Result<()> {
    // Sätt upp JSON-loggning
    let log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open("app.log")
        .expect("Failed to open log file");

    tracing_subscriber::fmt()
        .json()
        .with_max_level(tracing::Level::DEBUG)
        .with_writer(std::sync::Mutex::new(log_file))
        .init();

    info!("Programmet startar");

    //skapa data i cpun och skriv till ram
    let antal_element = 1 << 10;
    let första_talen = vec![1.0f32; antal_element];
    let andra_talen = vec![2.0f32; antal_element];

    info!(antal_element, "CPU-data skapad i RAM");

    println!("Building runner and loading PTX...");
    debug!("Laddar PTX-kernel från fil");
    let runner = CudaRunner::new("../rust_cuda_kernel/target/nvptx64-nvidia-cuda/release/deps/rust_cuda_kernel.ptx")?;
    info!("PTX-kernel laddad och CUDA-kontext skapad");

    println!("Running GPU kernel...");
    info!("Startar GPU-kernel");
    let start = Instant::now();
    let summa_resultat = runner.run_vec_add(&första_talen, &andra_talen)?;
    let elapsed = start.elapsed();
    let elapsed_ms = elapsed.as_secs_f64() * 1000.0;

    println!("GPU elapsed: {:?}", elapsed);
    info!(
        elapsed_ms,
        throughput_gflops = (antal_element as f64 / elapsed.as_secs_f64()) / 1e9,
        "GPU-kernel klar"
    );

    debug!("Verifierar resultat");
    for i in 0..antal_element {
        if (summa_resultat[i] - (första_talen[i] + andra_talen[i])).abs() > 1e-6 {
            error!(index = i, actual = summa_resultat[i], expected = första_talen[i] + andra_talen[i], "Verifieringsfel");
            println!("Mismatch at {}: c={}, expected={}", i, summa_resultat[i], första_talen[i] + andra_talen[i]);
            return Ok(());
        }
    }
    println!("Verification OK for {} elements!", antal_element);
    info!(antal_element, "Verifiering OK");

    Ok(())
}
