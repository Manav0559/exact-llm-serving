| workload | variant | executor | fast_selftest | final_logits | forwards_prefill | forwards_decode | prefix_chunks_reused | full_prompt_hits | follower_tokens | calib_decode_ms | calib_chunk_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| burst | baseline |  |  |  | 30 | 276 | 0 | 0 | 0 |  |  |
| burst | optimized | fast | ok | all | 24 | 276 | 6 | 2 | 0 | 17.58 | 26.31 |
| burst | ablation | solo | n/a | all | 22 | 276 | 8 | 4 | 0 | 37.03 | 37.08 |
| pressure | baseline |  |  |  | 52 | 308 | 0 | 0 | 0 |  |  |
| pressure | optimized | fast | ok | all | 48 | 308 | 4 | 0 | 0 | 17.58 | 26.31 |
| pressure | ablation | solo | n/a | all | 48 | 308 | 4 | 0 | 0 | 37.03 | 37.08 |
