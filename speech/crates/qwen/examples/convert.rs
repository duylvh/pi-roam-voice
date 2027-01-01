use std::{cell::Cell, env, path::PathBuf};
fn main() -> Result<(), String> {
    let args = env::args_os()
        .skip(1)
        .map(PathBuf::from)
        .collect::<Vec<_>>();
    if args.len() != 2 {
        return Err("convert OFFICIAL_DIR OUTPUT_DIR".into());
    }
    let last = Cell::new(0);
    qwen_engine::engine::convert(&args[0], &args[1], &|p| {
        let v = (p * 100.) as i32;
        if v >= last.get() + 5 || v == 100 {
            eprintln!("{v}%");
            last.set(v)
        }
    })
}
