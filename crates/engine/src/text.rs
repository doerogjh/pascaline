//! Guesses from the conversation itself: code that is edited, names and quotations come again word for word.
use std::collections::HashMap;

/// So many equal tokens have to stand before a place for its continuation to be a guess.
const SAME: usize = 8;

#[derive(Default)]
pub(crate) struct Text {
    seen: Vec<u32>,
    /// Behind which position the last `SAME` tokens had this hash the last time. Different tokens may share one.
    at: HashMap<u64, u32>,
    /// For every token of `seen` that is in `at`, what was there before it: a text that is cut finds what a new one would.
    older: Vec<Option<u32>>,
}

fn hash(t: &[u32]) -> u64 {
    t.iter().fold(0, |h: u64, &t| (h ^ t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29))
}

impl Text {
    /// `tokens` run at position `pos`. What stood there before was taken back.
    pub fn run(&mut self, pos: usize, tokens: &[u32]) {
        self.cut(pos);
        self.seen.extend(tokens);
    }

    fn cut(&mut self, pos: usize) {
        while self.older.len() > pos {
            let (i, old) = (self.older.len() - 1, self.older.pop().unwrap());
            if i + 1 >= SAME {
                let h = hash(&self.seen[i + 1 - SAME..=i]);
                match old {
                    Some(p) => self.at.insert(h, p),
                    None => self.at.remove(&h),
                };
            }
        }
        self.seen.truncate(pos);
    }

    /// Another conversation is in the engine now.
    pub fn set(&mut self, tokens: &[u32]) {
        self.run(0, tokens);
    }

    /// Up to `most` guesses for what comes after the first `pos` tokens and `t`.
    pub fn follow(&mut self, pos: usize, t: u32, most: usize) -> Vec<u32> {
        // after a rewind of an unknown conversation there may be nothing
        if self.seen.len() < pos || pos + 1 < SAME {
            return vec![];
        }
        self.cut(pos);
        for i in self.older.len()..pos {
            self.older.push(if i + 1 < SAME { None } else { self.at.insert(hash(&self.seen[i + 1 - SAME..=i]), i as u32 + 1) });
        }
        let mut end = self.seen[pos + 1 - SAME..].to_vec();
        end.push(t);
        let Some(p) = self.at.get(&hash(&end)).map(|&p| p as usize).filter(|&p| p <= pos && self.seen[p - SAME..p] == end[..]) else { return vec![] };
        // a repetition shorter than the guess goes on with itself
        let mut out = vec![];
        for i in p..p + most {
            out.push(if i < pos { self.seen[i] } else if i == pos { t } else { out[i - pos - 1] });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows() {
        let mut x = Text::default();
        let a: Vec<u32> = (0..40).collect();
        x.run(0, &a);
        x.run(40, &a[5..12]);
        assert_eq!(x.follow(47, 12, 3), [13, 14, 15]);
        assert_eq!(x.follow(47, 99, 3), []);
        // a guess that was wrong is taken back
        x.run(47, &[12, 13, 77]);
        assert_eq!(x.follow(49, 14, 4), [15, 16, 17, 18]);
        // the older place is found again when the newer one is gone
        x.run(49, &a[14..30]);
        assert_eq!(x.follow(65, 1, 1), []);
        x.run(48, &a[13..20]);
        assert_eq!(x.follow(48, 13, 3), [14, 15, 16]);
        assert_eq!(x.at.len(), x.older.len() + 1 - SAME - 1);
        // its own end
        x.run(0, &[7; 20]);
        assert_eq!(x.follow(20, 7, 5), [7; 5]);
        x.set(&a);
        assert_eq!(x.follow(20, 20, 2), [21, 22][..0]);
        // too short, or not known to the engine
        assert_eq!(x.follow(3, 3, 2), []);
        assert_eq!(x.follow(400, 3, 2), []);
    }
}
