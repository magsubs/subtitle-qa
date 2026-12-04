use std::path::PathBuf;
use std::process::Command;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples")
        .join(name)
}

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_subtitle-qa"))
}

#[test]
fn check_prints_a_per_line_report() {
    let out = bin()
        .args(["check", "--srt"])
        .arg(fixture("scene.srt"))
        .arg("--words")
        .arg(fixture("scene_words.json"))
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1), "findings exit with 1");
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("L2"), "{stdout}");
    assert!(stdout.contains("D1"), "{stdout}");
    assert!(stdout.contains("Keep moving."), "{stdout}");
    assert!(stdout.contains("4 finding(s)"), "{stdout}");
}

#[test]
fn check_json_and_lexicon() {
    let dir = std::env::temp_dir().join(format!("subtitle-qa-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let lexicon = dir.join("names.txt");
    std::fs::write(&lexicon, "# cast\nBrannagh\n").unwrap();
    let out = bin()
        .args(["check", "--json", "--srt"])
        .arg(fixture("scene.srt"))
        .arg("--words")
        .arg(fixture("scene_words.json"))
        .arg("--lexicon")
        .arg(&lexicon)
        .output()
        .unwrap();
    let hits: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(hits.as_array().unwrap().len(), 4);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn unknown_command_fails_cleanly() {
    let out = bin().arg("frobnicate").output().unwrap();
    assert_eq!(out.status.code(), Some(2));
}
