//! The owner's settings: `~/.config/pascaline/config`, on Windows `%APPDATA%\pascaline\config`, lines of `key = value`. Without the file everything has a default.
//! A mistake in it stops the program: one of the settings protects the graphics card.
use crate::Result;
use std::path::PathBuf;
use std::sync::OnceLock;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Config {
    /// Where to look for models.
    pub models: Vec<PathBuf>,
    /// The highest GPU memory clock offset, in MHz, at which a model may run. For cards that misread their memory at full speed.
    pub max_memory_offset: Option<i32>,
    /// The command that lowers it, for the message.
    pub memory_offset_command: Option<String>,
    pub cpu_isa: Option<String>,
    /// CPUs of the worker threads, such as 2,3.
    pub cpus: Option<String>,
}

fn var(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).filter(|d| !d.is_empty()).map(PathBuf::from)
}

pub fn home() -> Result<PathBuf> {
    let name = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    var(name).ok_or(format!("{name} is not set"))
}

/// Where the program keeps what it learns: usage profiles and speeds.
pub fn data() -> Result<PathBuf> {
    if cfg!(windows) { var("LOCALAPPDATA").map_or_else(|| home().map(|h| h.join("AppData/Local")), Ok) } else { home().map(|h| h.join(".local/share")) }.map(|d| d.join("pascaline"))
}

pub fn path() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("PASCALINE_CONFIG") {
        return Ok(p.into());
    }
    let (d, usual) = if cfg!(windows) { (var("APPDATA"), "AppData/Roaming") } else { (var("XDG_CONFIG_HOME"), ".config") };
    Ok(d.map_or_else(|| home().map(|h| h.join(usual)), Ok)?.join("pascaline").join("config"))
}

fn parse(text: &str) -> Result<Config> {
    let mut c = Config::default();
    for (i, l) in text.lines().enumerate() {
        let l = l.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let bad = |e: &str| format!("line {}: {e}", i + 1);
        let (k, v) = l.split_once('=').ok_or(bad("no `=`"))?;
        let v = v.trim();
        match k.trim() {
            // quotes keep a space at the end of a name
            "models" => {
                let v = v.strip_prefix('"').and_then(|v| v.strip_suffix('"')).unwrap_or(v);
                c.models.push(match v.strip_prefix("~/").or(v.strip_prefix("~\\")) {
                    Some(r) => home()?.join(r),
                    None => v.into(),
                })
            }
            "max_memory_offset" => c.max_memory_offset = Some(v.parse().map_err(|_| bad("max_memory_offset is a number of MHz, such as -1000"))?),
            "memory_offset_command" => c.memory_offset_command = Some(v.into()),
            "cpu_isa" => c.cpu_isa = Some(v.into()),
            "cpus" => c.cpus = Some(v.into()),
            k => return Err(bad(&format!("unknown setting \"{k}\""))),
        }
    }
    Ok(c)
}

/// Read once.
pub fn get() -> Result<&'static Config> {
    static C: OnceLock<Result<Config>> = OnceLock::new();
    C.get_or_init(|| {
        let p = path()?;
        match std::fs::read_to_string(&p) {
            Ok(t) => parse(&t).map_err(|e| format!("{}: {e}", p.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && std::env::var_os("PASCALINE_CONFIG").is_none() => Ok(Config::default()),
            Err(e) => Err(format!("{}: {e}", p.display())),
        }
    })
    .as_ref()
    .map_err(|e| e.clone())
}

/// A file somewhere below the model directories of the settings. The tests use the owner's models if they are there.
pub fn find(name: &str) -> Option<PathBuf> {
    fn look(d: PathBuf, name: &str, depth: usize) -> Option<PathBuf> {
        let p = d.join(name);
        if p.is_file() {
            return Some(p);
        }
        let below = std::fs::read_dir(d).ok().filter(|_| depth > 0)?;
        below.flatten().filter(|e| e.file_type().is_ok_and(|t| t.is_dir())).find_map(|e| look(e.path(), name, depth - 1))
    }
    get().ok()?.models.iter().find_map(|d| look(d.clone(), name, 2))
}

/// Every model file below the model directories of the settings, for the tests. Of a split model only the first part.
pub fn files() -> Vec<PathBuf> {
    fn look(d: &std::path::Path, depth: usize, to: &mut Vec<PathBuf>) {
        for p in std::fs::read_dir(d).into_iter().flatten().flatten().map(|e| e.path()) {
            let name = p.file_name().unwrap_or_default().to_string_lossy();
            if p.is_dir() && depth > 0 {
                look(&p, depth - 1, to);
            } else if name.ends_with(".gguf") && !name.starts_with("ple-") && (!name.contains("-of-") || name.contains("-00001-of-")) {
                to.push(p);
            }
        }
    }
    let mut v = vec![];
    get().iter().flat_map(|c| &c.models).for_each(|d| look(d, 2, &mut v));
    v.sort();
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings() {
        let c = parse("# mine\nmodels = /a b\nmodels = \"/c \"\n\nmax_memory_offset = -1000\ncpus=2,3\n").unwrap();
        assert_eq!(c, Config { models: vec!["/a b".into(), "/c ".into()], max_memory_offset: Some(-1000), cpus: Some("2,3".into()), ..Default::default() });
        // a wrong safety setting must not be ignored
        assert!(parse("max_memory_offset = low").is_err());
        assert!(parse("max_memory_ofset = -1000").is_err());
        assert!(parse("just words").is_err());
    }
}
