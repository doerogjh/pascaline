use crate::Result;
use cuda::Event;

/// GPU time per operation, from CUDA events between them.
#[derive(Default)]
pub struct Profile {
    free: Vec<Event>,
    marks: Vec<(&'static str, Event)>,
    /// (operation, milliseconds, count)
    pub total: Vec<(&'static str, f64, u64)>,
}

impl Profile {
    pub(crate) fn mark(&mut self, what: &'static str) -> Result<()> {
        let e = match self.free.pop() {
            Some(e) => e,
            None => Event::new(true)?,
        };
        e.record()?;
        self.marks.push((what, e));
        Ok(())
    }
    pub(crate) fn start(&mut self) -> Result<()> {
        self.mark("")
    }
    /// Call after the GPU finished.
    pub(crate) fn collect(&mut self) -> Result<()> {
        let m = std::mem::take(&mut self.marks);
        for p in m.windows(2) {
            let what = p[1].0;
            if what.is_empty() {
                continue;
            }
            let ms = p[1].1.ms_since(&p[0].1)? as f64;
            match self.total.iter_mut().find(|t| t.0 == what) {
                Some(t) => {
                    t.1 += ms;
                    t.2 += 1;
                }
                None => self.total.push((what, ms, 1)),
            }
        }
        self.free.extend(m.into_iter().map(|m| m.1));
        Ok(())
    }
}
