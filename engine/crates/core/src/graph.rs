/// Minimal job graph. Passes are recorded in order. wgpu inserts barriers
/// between compute and render uses of the same buffer. No CPU copy needed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PassKind { Compute, Render }

pub struct Pass { pub name: &'static str, pub kind: PassKind }

#[derive(Default)]
pub struct Graph { pub passes: Vec<Pass> }

impl Graph {
    pub fn add(&mut self, name: &'static str, kind: PassKind) { self.passes.push(Pass { name, kind }); }
    pub fn clear(&mut self) { self.passes.clear(); }
}
