pub mod audit;
pub mod glb;
pub mod hair_sim;
pub mod skin;

use std::env;
use std::path::Path;
use std::process;
use std::time::Instant;

use glb::GlbFile;

fn main() {
    if let Err(err) = run_cli() {
        eprintln!("dhyana-forge error: {}", err);
        process::exit(1);
    }
}

fn run_cli() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Err("Missing subcommand".to_string());
    }

    match args[1].as_str() {
        "audit" => {
            if args.len() < 3 {
                return Err("Usage: dhyana-forge audit <glb_path> [--json]".to_string());
            }
            let glb_path = Path::new(&args[2]);
            let emit_json = args[3..].iter().any(|a| a == "--json");

            let t_load = Instant::now();
            let glb = GlbFile::load(glb_path)?;
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

            let report = audit::run_audit(&glb);
            if emit_json {
                let text = serde_json::to_string_pretty(&report)
                    .map_err(|e| format!("Failed to serialize audit JSON: {}", e))?;
                println!("{}", text);
            } else {
                println!(
                    "Loaded '{}' ({} bytes BIN) in {:.2} ms",
                    glb_path.display(),
                    glb.bin.len(),
                    load_ms
                );
                audit::print_audit_summary(&report);
            }
            Ok(())
        }
        "skin-craft" => {
            if args.len() < 4 {
                return Err("Usage: dhyana-forge skin-craft <in_glb> <out_glb>".to_string());
            }
            let in_path = Path::new(&args[2]);
            let out_path = Path::new(&args[3]);
            let t_total = Instant::now();

            let t_load = Instant::now();
            let mut glb = GlbFile::load(in_path)?;
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

            let t_skin = Instant::now();
            let skin_report = skin::run_skin_craft(&mut glb)?;
            let skin_ms = t_skin.elapsed().as_secs_f64() * 1000.0;

            let t_save = Instant::now();
            glb.save(out_path)?;
            let save_ms = t_save.elapsed().as_secs_f64() * 1000.0;
            let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

            println!(
                "=== Dhyana-Forge Skin-Craft Complete in {:.2} ms (load={:.2} ms | skin={:.2} ms | save={:.2} ms) ===",
                total_ms, load_ms, skin_ms, save_ms
            );
            println!("Result: {}", skin_report);
            Ok(())
        }
        "hair-sim" => {
            if args.len() < 4 {
                return Err("Usage: dhyana-forge hair-sim <in_glb> <out_glb>".to_string());
            }
            let in_path = Path::new(&args[2]);
            let out_path = Path::new(&args[3]);
            let t_total = Instant::now();

            let t_load = Instant::now();
            let mut glb = GlbFile::load(in_path)?;
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

            let t_hair = Instant::now();
            let hair_report = hair_sim::run_hair_sim(&mut glb)?;
            let hair_ms = t_hair.elapsed().as_secs_f64() * 1000.0;

            let t_save = Instant::now();
            glb.save(out_path)?;
            let save_ms = t_save.elapsed().as_secs_f64() * 1000.0;
            let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

            println!(
                "=== Dhyana-Forge Hair-Sim Complete in {:.2} ms (load={:.2} ms | hair={:.2} ms | save={:.2} ms) ===",
                total_ms, load_ms, hair_ms, save_ms
            );
            println!("Result: {}", hair_report);
            Ok(())
        }
        "enhance" => {
            if args.len() < 4 {
                return Err("Usage: dhyana-forge enhance <in_glb> <out_glb>".to_string());
            }
            let in_path = Path::new(&args[2]);
            let out_path = Path::new(&args[3]);
            let t_total = Instant::now();

            let t_load = Instant::now();
            let mut glb = GlbFile::load(in_path)?;
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

            let t_skin = Instant::now();
            let skin_report = skin::run_skin_craft(&mut glb)?;
            let skin_ms = t_skin.elapsed().as_secs_f64() * 1000.0;

            let t_hair = Instant::now();
            let hair_report = hair_sim::run_hair_sim(&mut glb)?;
            let hair_ms = t_hair.elapsed().as_secs_f64() * 1000.0;

            let t_save = Instant::now();
            glb.save(out_path)?;
            let save_ms = t_save.elapsed().as_secs_f64() * 1000.0;

            let t_audit = Instant::now();
            let audit_report = audit::run_audit(&glb);
            let audit_ms = t_audit.elapsed().as_secs_f64() * 1000.0;
            let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

            println!("=== Dhyana-Forge Single-Pass Enhance Pipeline ===");
            println!(
                "Breakdown: total={:.2} ms | load={:.2} ms | skin_craft={:.2} ms | hair_sim={:.2} ms | save={:.2} ms | audit={:.2} ms",
                total_ms, load_ms, skin_ms, hair_ms, save_ms, audit_ms
            );
            println!("Skin-Craft: {}", skin_report);
            println!("Hair-Sim:   {}", hair_report);
            audit::print_audit_summary(&audit_report);
            Ok(())
        }
        "--help" | "-h" | "help" => {
            print_usage();
            Ok(())
        }
        other => {
            print_usage();
            Err(format!("Unknown subcommand '{}'", other))
        }
    }
}

fn print_usage() {
    println!("dhyana-forge v0.2.0 - High-Speed Rust 3D Character Forge");
    println!("Usage:");
    println!("  dhyana-forge audit <glb_path> [--json]");
    println!("  dhyana-forge skin-craft <in_glb> <out_glb>");
    println!("  dhyana-forge hair-sim <in_glb> <out_glb>");
    println!("  dhyana-forge enhance <in_glb> <out_glb>");
}
