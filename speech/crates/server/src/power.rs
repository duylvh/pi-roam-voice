//! Whether this machine runs on its battery now. Asked once as an answer begins: no process is started and nothing of the
//! system is changed. `None`: it doesn't say.

/// `VOICE_SAVE` (`1`: always, `0`: never) before what the machine says.
pub fn saving() -> bool {
    match std::env::var("VOICE_SAVE").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => on_battery() == Some(true),
    }
}

#[cfg(target_os = "macos")]
fn on_battery() -> Option<bool> {
    use std::ffi::{c_char, c_void, CStr};
    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn IOPSCopyPowerSourcesInfo() -> *const c_void;
        fn IOPSGetProvidingPowerSourceType(snapshot: *const c_void) -> *const c_void;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFRelease(object: *const c_void);
        fn CFStringGetCString(value: *const c_void, out: *mut c_char, capacity: isize, encoding: u32) -> u8;
    }
    const UTF8: u32 = 0x0800_0100;
    let mut name = [0 as c_char; 32];
    // SAFETY: the snapshot is ours and released once; the string is part of it, and copied while it lives. A copy that
    // succeeds ends with a zero within `name`.
    unsafe {
        let snapshot = IOPSCopyPowerSourcesInfo();
        if snapshot.is_null() {
            return None;
        }
        let source = IOPSGetProvidingPowerSourceType(snapshot);
        let copied = !source.is_null() && CFStringGetCString(source, name.as_mut_ptr(), name.len() as isize, UTF8) != 0;
        CFRelease(snapshot);
        match copied.then(|| CStr::from_ptr(name.as_ptr()).to_bytes())? {
            b"Battery Power" => Some(true),
            b"AC Power" => Some(false),
            _ => None, // a UPS
        }
    }
}

#[cfg(windows)]
fn on_battery() -> Option<bool> {
    /// `SYSTEM_POWER_STATUS`.
    #[repr(C)]
    #[derive(Default)]
    struct Status {
        line: u8,
        battery: u8,
        percent: u8,
        saver: u8,
        seconds: u32,
        full_seconds: u32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetSystemPowerStatus(status: *mut Status) -> i32;
    }
    let mut status = Status::default();
    // SAFETY: a structure of the system's layout, written during the call only.
    let told = unsafe { GetSystemPowerStatus(&mut status) } != 0;
    match status.line {
        0 if told => Some(true),
        1 if told => Some(false),
        _ => None,
    }
}

#[cfg(target_os = "linux")]
fn on_battery() -> Option<bool> {
    supplies(std::path::Path::new("/sys/class/power_supply"))
}

/// What the kernel's folder of power supplies says: a plugged one counts, then the machine's own battery (not a mouse's).
#[cfg(any(test, target_os = "linux"))]
fn supplies(folder: &std::path::Path) -> Option<bool> {
    let mut drained = None;
    for supply in std::fs::read_dir(folder).ok()?.flatten() {
        let read = |name: &str| std::fs::read_to_string(supply.path().join(name)).unwrap_or_default().trim().to_string();
        match read("type").as_str() {
            "Mains" | "USB" if read("online") == "1" => return Some(false),
            "Battery" if read("scope") != "Device" => match read("status").as_str() {
                "Discharging" => drained = Some(true),
                "Charging" | "Full" | "Not charging" => drained = drained.or(Some(false)),
                _ => {}
            },
            _ => {}
        }
    }
    drained
}

#[cfg(not(any(target_os = "macos", windows, target_os = "linux")))]
fn on_battery() -> Option<bool> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plug_counts_before_a_battery_and_a_mouse_not_at_all() {
        let folder = std::env::temp_dir().join(format!("pi-speech-power-{}", std::process::id()));
        let supply = |name: &str, files: &[(&str, &str)]| {
            std::fs::create_dir_all(folder.join(name)).unwrap();
            files.iter().for_each(|(file, text)| std::fs::write(folder.join(name).join(file), format!("{text}\n")).unwrap());
        };
        assert_eq!(supplies(&folder), None);
        supply("mouse", &[("type", "Battery"), ("scope", "Device"), ("status", "Discharging")]);
        assert_eq!(supplies(&folder), None);
        supply("BAT0", &[("type", "Battery"), ("status", "Discharging")]);
        supply("AC", &[("type", "Mains"), ("online", "0")]);
        assert_eq!(supplies(&folder), Some(true));
        supply("AC", &[("online", "1")]);
        assert_eq!(supplies(&folder), Some(false));
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn this_machine_answers() {
        let _ = on_battery();
    }
}
