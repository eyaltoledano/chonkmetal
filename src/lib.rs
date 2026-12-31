//! `chonkmetal` — Clean-slate pure Rust + Metal 3.2 inference engine for Mistral 5 Nano
//! (`NemoChonk-Nano-95B-A7B-Preview`), built natively on `para-core` for Paracode.

pub mod ane;
pub mod chat_protocol;
pub mod checkpoints;
pub mod faults;
pub mod config;
pub mod dflash2;
pub mod dflash2_replay;
pub mod drafter;
pub mod encode_pool;
pub mod l2_prefix;
pub mod lane_drafter;
pub mod lora;
pub mod metal;
pub mod model;
pub mod prefill_yield;
pub mod residency;
pub mod safetensors;
pub mod scheduler;
pub mod server;
pub mod shard_load;
pub mod speculate;
pub mod state;
pub mod tekken;
pub mod weights;
