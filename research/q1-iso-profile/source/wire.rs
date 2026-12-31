//! Exact prospective metadata and immutable capture framing. No seeds are
//! embedded here: the owner supplies the reviewed per-slot text and exclusion.
use sha2::{Digest, Sha256};
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub const N: usize = 8;
pub const PANEL: usize = 128;
pub const BATCH: usize = 32;
#[allow(dead_code)] // The independent scorer reads the four explicit clocks.
pub const STEPS: u32 = 128;
pub const CLOCKS: [u32; 4] = [0, 8, 32, 128];
pub const ARMS: usize = 54;
pub const TRAIN_MAGIC: &[u8] = b"TS-Q1-ISO-PROFILE-TRAIN-v1\0";
pub const EVAL_MAGIC: &[u8] = b"TS-Q1-ISO-PROFILE-EVAL-v1\0";
pub fn sha(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}
pub fn hex(x: &[u8]) -> String {
    x.iter().map(|b| format!("{b:02x}")).collect()
}
pub fn unhex32(text: &str) -> Result<[u8; 32]> {
    if text.len() != 64
        || !text
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
    {
        return Err("noncanonical digest".into());
    }
    let mut x = [0; 32];
    for (i, value) in x.iter_mut().enumerate() {
        *value = u8::from_str_radix(&text[2 * i..2 * i + 2], 16)?;
    }
    Ok(x)
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Spec {
    pub slot: usize,
    pub init: u64,
    pub train: u64,
    pub panel: u64,
    pub exclusion_count: usize,
    pub exclusion_sha: [u8; 32],
}
impl Spec {
    pub fn block(self) -> usize {
        self.slot / 9
    }
    pub fn profile(self) -> usize {
        (self.slot % 9) / 3
    }
    pub fn power_index(self) -> usize {
        self.slot % 3
    }
    pub fn power(self) -> f64 {
        [0.0, 0.25, 0.75][self.power_index()]
    }
    pub fn profile_name(self) -> &'static str {
        ["H", "A", "G"][self.profile()]
    }
    pub fn canonical(self) -> String {
        format!(
            "TS-Q1-ISO-PROFILE-SPEC-v1\nslot={}\ninitialization={}\ntrain={}\npanel={}\nexclusion-count={}\nexclusion-sha256={}\nn=8,width=32,heads=4,layers=2,FFN=64,Ring,dense,rank-one-position,lag1-beta1.5\nAdamW-.003-.9-.99-1e-8-.01,updates=128,batch=32,checkpoints=0,8,32,128\nassessment=128,full-C8\n",
            self.slot,
            self.init,
            self.train,
            self.panel,
            self.exclusion_count,
            hex(&self.exclusion_sha)
        )
    }
    pub fn parse(raw: &[u8]) -> Result<Self> {
        let mut l = std::str::from_utf8(raw)?.lines();
        if l.next() != Some("TS-Q1-ISO-PROFILE-SPEC-v1") {
            return Err("invalid spec magic".into());
        }
        let mut val = |p: &str| -> Result<&str> {
            Ok(l.next()
                .ok_or("short spec")?
                .strip_prefix(p)
                .ok_or("spec field")?)
        };
        let s = Self {
            slot: val("slot=")?.parse()?,
            init: val("initialization=")?.parse()?,
            train: val("train=")?.parse()?,
            panel: val("panel=")?.parse()?,
            exclusion_count: val("exclusion-count=")?.parse()?,
            exclusion_sha: unhex32(val("exclusion-sha256=")?)?,
        };
        if s.slot >= ARMS
            || s.init == s.train
            || s.init == s.panel
            || s.train == s.panel
            || s.exclusion_count == 0
            || s.canonical().as_bytes() != raw
        {
            return Err("invalid or noncanonical spec".into());
        }
        Ok(s)
    }
    pub fn exclusion(self, bytes: &[u8]) -> Result<std::collections::BTreeSet<Vec<u8>>> {
        if bytes.len()
            != self
                .exclusion_count
                .checked_mul(16)
                .ok_or("exclusion length overflow")?
            || sha(bytes) != self.exclusion_sha
        {
            return Err("owner exclusion identity mismatch".into());
        }
        let mut set = std::collections::BTreeSet::new();
        let mut prev: Option<&[u8]> = None;
        for item in bytes.chunks_exact(16) {
            if item.iter().any(|b| *b >= 16)
                || prev.is_some_and(|p| p >= item)
                || !set.insert(item.to_vec())
            {
                return Err("invalid/noncanonical owner exclusion union".into());
            }
            prev = Some(item);
        }
        Ok(set)
    }
}
#[allow(dead_code)] // Only the native capture writer uses this shared wire helper.
pub fn put_u64(out: &mut Vec<u8>, n: u64) {
    out.extend(n.to_le_bytes());
}
pub fn take<'a>(input: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (a, b) = input.split_at_checked(n).ok_or("truncated capture")?;
    *input = b;
    Ok(a)
}
pub fn read_u64(input: &mut &[u8]) -> Result<u64> {
    Ok(u64::from_le_bytes(take(input, 8)?.try_into()?))
}
#[allow(dead_code)] // Only the native capture writer uses this shared wire helper.
pub fn blob(out: &mut Vec<u8>, data: &[u8]) {
    put_u64(out, data.len() as u64);
    out.extend(data)
}
pub fn read_blob<'a>(input: &mut &'a [u8]) -> Result<&'a [u8]> {
    let len = usize::try_from(read_u64(input)?)?;
    take(input, len)
}
