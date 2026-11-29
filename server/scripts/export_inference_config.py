"""Extract only runtime architecture and prompt settings from a local checkpoint config."""
import argparse
from pathlib import Path
from omegaconf import OmegaConf
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
c=OmegaConf.load(a.source)
# Resolve references before discarding trainer/dataset construction sections.

allowed={'action_horizon','image_size','max_history_keyframes','history_images_first','pad_history_images','history_keyframe_strategy','image_mode','segment_image_order','rgb_frame_identity','include_history_keyframes','history_steps','num_frames','use_delta_action','action_in_ego','pred_action_token','manipulation_token','subtask_start_token','subtask_end_token','router_prompt_template_grasp','router_prompt_template_put','action_prompt_template_grasp_true','action_prompt_template_grasp_false','action_route_format','subtask_prompt_template'}
section='router_data' if c.datasets.get('router_data') is not None else 'vla_data'
allowed.update({'action_supervision','CoT_prompt','pred_bbox_token','fast_token_prefix','fast_token_start','fast_token_end','norm_stats_path','router_prompt_template_fast_token_ce_grasp','router_prompt_template_fast_token_ce_put','num_action_tokens'})
router={k:v for k,v in c.datasets[section].items() if k in allowed}
for name in ('base_vlm',):
 if name in c.framework.qwenvl:c.framework.qwenvl[name]='/path/to/'+Path(str(c.framework.qwenvl[name])).name
out={'framework':OmegaConf.to_container(c.framework,resolve=True),'datasets':{section:router}}
out['framework'].get('action_model',{}).pop('memory',None)
if 'norm_stats_path' in router:router['norm_stats_path']='/path/to/weights/'+Path(str(router['norm_stats_path'])).name
out['framework'].get('qwenvl',{}).pop('history_compression',None)
a.output.parent.mkdir(parents=True,exist_ok=True);OmegaConf.save(OmegaConf.create(out),a.output)
