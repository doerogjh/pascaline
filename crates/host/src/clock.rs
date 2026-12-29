//! Dates and times of day where the computer stands.
use crate::sys::local_time;
use std::time::{SystemTime, UNIX_EPOCH};

const DAYS: [&str; 7] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
const MONTHS: [&str; 12] = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];

/// Seconds since 1970.
pub fn now() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64)
}

/// `at`, in seconds since 1970, written as `strftime` does it in English. What it does not know stays as it is.
pub fn format(at: i64, how: &str) -> String {
    write(local_time(at), how)
}

fn write([year, month, day, hour, minute, second]: [i32; 6], how: &str) -> String {
    let before = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334][(month - 1).rem_euclid(12) as usize];
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let of_year = before + day + i32::from(leap && month > 2);
    // days since a Sunday
    let y = year - 1;
    let weekday = DAYS[(y * 365 + y / 4 - y / 100 + y / 400 + of_year).rem_euclid(7) as usize];
    let name = MONTHS[(month - 1).rem_euclid(12) as usize];
    let noon = if hour < 12 { "AM" } else { "PM" };
    let mut out = String::new();
    let mut c = how.chars();
    while let Some(k) = c.next() {
        if k != '%' {
            out.push(k);
            continue;
        }
        let mut k = c.next().unwrap_or('%');
        // no zeros in front
        let bare = k == '-';
        if bare {
            k = c.next().unwrap_or('-');
        }
        let two = |n: i32| if bare { n.to_string() } else { format!("{n:02}") };
        out += &match k {
            'Y' => year.to_string(),
            'y' => two(year % 100),
            'm' => two(month),
            'd' => two(day),
            'e' => if bare { day.to_string() } else { format!("{day:2}") },
            'H' => two(hour),
            'I' => two((hour + 11) % 12 + 1),
            'M' => two(minute),
            'S' => two(second),
            'j' => if bare { of_year.to_string() } else { format!("{of_year:03}") },
            'p' => noon.into(),
            'A' => weekday.into(),
            'a' => weekday[..3].into(),
            'B' => name.into(),
            'b' | 'h' => name[..3].into(),
            'F' => format!("{year}-{month:02}-{day:02}"),
            'T' => format!("{hour:02}:{minute:02}:{second:02}"),
            'R' => format!("{hour:02}:{minute:02}"),
            'D' => format!("{month:02}/{day:02}/{:02}", year % 100),
            'n' => "\n".into(),
            't' => "\t".into(),
            '%' => "%".into(),
            k => format!("%{}{k}", if bare { "-" } else { "" }),
        };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_as_strftime_writes_them() {
        let t = [2024, 2, 29, 0, 5, 9];
        assert_eq!(write(t, "%A, %d %B %Y; %a %b %e; %-d.%-m.%y"), "Thursday, 29 February 2024; Thu Feb 29; 29.2.24");
        assert_eq!(write(t, "%H:%M:%S = %T, %I %p, %j, %F, 100%%, %Q"), "00:05:09 = 00:05:09, 12 AM, 060, 2024-02-29, 100%, %Q");
        assert_eq!(write([2026, 12, 31, 13, 0, 0], "%A %j %I%p|%e|%"), "Thursday 365 01PM|31|%");
        assert_eq!(write([2000, 1, 1, 12, 0, 0], "%A %e %-I"), "Saturday  1 12");
        // the system agrees with itself, whatever the time zone is
        let day = |at: i64| format(at, "%F");
        assert!(["1970-01-01", "1969-12-31"].contains(&&day(0)[..]) && day(1_709_208_000).starts_with("2024-02-"), "{} {}", day(0), day(1_709_208_000));
        assert!(now() > 1_700_000_000);
    }
}
