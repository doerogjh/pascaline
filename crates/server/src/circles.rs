//! Notices that a text goes round in circles.
use std::collections::{HashMap, VecDeque};

/// Longest passage whose exact repetition is noticed.
const SPAN: usize = 1024;
/// Tokens in the passages that are counted, and how many of the last ones are looked at.
const GRAM: usize = 6;
const LATELY: usize = 384;

#[derive(Default)]
pub struct Circles {
    said: Vec<u32>,
    /// `same[p - 1]`: so many of the last tokens are equal to the ones `p` places before them.
    same: Vec<u32>,
    grams: HashMap<[u32; GRAM], u32>,
    /// Whether each of the last tokens ended a passage that had come up twice before.
    lately: VecDeque<bool>,
    stale: usize,
}

impl Circles {
    pub fn push(&mut self, t: u32) {
        if self.same.is_empty() {
            self.same = vec![0; SPAN];
        }
        // newest first: the token `p` places back is the p-th
        for (n, &old) in self.same.iter_mut().zip(self.said.iter().rev()) {
            *n = if old == t { *n + 1 } else { 0 };
        }
        self.said.push(t);
        let old = self.said.last_chunk::<GRAM>().is_some_and(|g| {
            let n = self.grams.entry(*g).or_insert(0);
            *n += 1;
            *n > 2
        });
        self.stale += old as usize;
        self.lately.push_back(old);
        if self.lately.len() > LATELY {
            self.stale -= self.lately.pop_front().unwrap() as usize;
        }
    }

    /// The last tokens are one passage over and over: at least `times` times, and at least `least` tokens in all.
    pub fn exact(&self, times: usize, least: usize) -> bool {
        self.same.iter().enumerate().any(|(i, &n)| n as usize + i + 1 >= (times * (i + 1)).max(least))
    }

    /// Nearly everything said lately had been said at least twice before, in whatever order.
    pub fn stale(&self) -> bool {
        self.lately.len() == LATELY && self.stale * 5 >= LATELY * 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(t: impl IntoIterator<Item = u32>) -> Circles {
        let mut c = Circles::default();
        t.into_iter().for_each(|t| c.push(t));
        c
    }

    #[test]
    fn circles() {
        // a long text without repetition, then with a passage four times
        let text = |n: u32| (0..n).map(|i| i.wrapping_mul(2654435761) >> 12);
        assert!(!all(text(3000)).exact(3, 96) && !all(text(3000)).stale());
        let again = text(500).chain((0..200).cycle().take(800));
        assert!(all(again.clone()).exact(4, 96) && !all(again).exact(5, 96));
        // a rule of dashes is no circle yet, but endless ones are
        assert!(!all(text(50).chain([7; 80])).exact(3, 96) && all([7; 97]).exact(3, 96));
        // sentences that come back in another order each time
        let s = |k: u32| (0..20).map(move |i| k * 100 + i);
        let mixed = (0..60u32).flat_map(|i| s(i * i % 7));
        assert!(all(mixed).stale());
        // code that is written twice, first in thoughts and then for real
        assert!(!all(text(1500).chain(text(1500))).stale());
    }
}
