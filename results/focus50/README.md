# Four-task follow-up

The follow-up contains [200 episode outcomes](episodes.csv), [per-task results](comparison.csv), and [condition-level analysis for all 51 failures](failure_cases.json). There are five seed groups of ten episodes for each task. The columns for videos and traces link the four featured cases by paths relative to this directory.

| Task | Scene seed | Observation | Evidence |
| --- | ---: | --- | --- |
| `stack_blocks_two` | 200003 | The green cube lands beside the red one. The right hand retracts after replanning. | [Video](cases/stack_blocks_two/episode.mp4) · [Input at step 288](cases/stack_blocks_two/observation.jpg) · [States](cases/stack_blocks_two/states.jsonl) |
| `place_bread_skillet` | 200012 | Bread leaves the placement area while the skillet continues to be manipulated. | [Video](cases/place_bread_skillet/episode.mp4) · [States](cases/place_bread_skillet/states.jsonl) |
| `pick_diverse_bottles` | 100007 | One bottle tips over. Later commands raise the grippers and one bottle remains on the table. | [Video](cases/pick_diverse_bottles/episode.mp4) · [Input at step 72](cases/pick_diverse_bottles/observation.jpg) · [States](cases/pick_diverse_bottles/states.jsonl) |
| `lift_pot` | 100003 | Pot height initially increases and then drops. The left TCP ends outside the handle distance tolerance. | [Video](cases/lift_pot/episode.mp4) · [States](cases/lift_pot/states.jsonl) |

The videos show the actual simulator head camera. Playback is at 10 FPS with one frame per control action plus the final state. Inference pauses are excluded from playback timing. State records are sampled every five actions and include object poses, the last commanded action, contact information, and task conditions. Units are metres and radians where applicable.
