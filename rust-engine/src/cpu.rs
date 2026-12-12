#[cfg(windows)]
pub fn limit() {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessAffinityMask(process: isize, allowed: *mut usize, system: *mut usize) -> i32;
        fn SetProcessAffinityMask(process: isize, mask: usize) -> i32;
    }
    let percent = std::env::var("CHESS_CPU_PERCENT")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|p| *p <= 100)
        .unwrap_or(20);
    if percent == 0 {
        return;
    }
    let (mut allowed, mut system) = (0usize, 0usize);
    // SAFETY: the pseudo-handle is for this process and both outputs are live.
    unsafe {
        let process = GetCurrentProcess();
        if GetProcessAffinityMask(process, &mut allowed, &mut system) == 0 {
            panic!(
                "Cannot read CPU affinity: {}",
                std::io::Error::last_os_error()
            );
        }
        let budget = (system.count_ones() * percent / 100).max(1);
        // All workers share the same lowest available processors.
        while allowed.count_ones() > budget {
            allowed ^= 1usize << (usize::BITS - 1 - allowed.leading_zeros());
        }
        if SetProcessAffinityMask(process, allowed) == 0 {
            panic!(
                "Cannot limit CPU affinity: {}",
                std::io::Error::last_os_error()
            );
        }
    }
}

#[cfg(not(windows))]
pub fn limit() {}
