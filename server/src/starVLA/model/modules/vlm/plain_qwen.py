"""Plain Qwen2.5/3 VL inference wrapper; no spatial-memory extensions."""
import torch
from torch import nn
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration,Qwen3VLForConditionalGeneration
from qwen_vl_utils import process_vision_info
from starVLA.model.modules.vlm.special_tokens import prepare_qwen_special_tokens
from crossfly_policies.utils import initialize_overwatch
class PlainQwenInterface(nn.Module):
 def __init__(self,config,**kwargs):
  super().__init__();self.config=config;c=config.framework.qwenvl;name=str(c.base_vlm)
  if c.get('openfly',False) or c.get('history_compression',{}).get('enabled',False):raise ValueError('Only plain VL inference is included')
  cls=Qwen3VLForConditionalGeneration if 'Qwen3-VL' in name else Qwen2_5_VLForConditionalGeneration
  self.model=cls.from_pretrained(name,attn_implementation=c.get('attn_implementation','sdpa'),torch_dtype=torch.bfloat16)
  self.processor=AutoProcessor.from_pretrained(name);self.processor.tokenizer.padding_side='left'
  prepared=prepare_qwen_special_tokens(model=self.model,tokenizer=self.processor.tokenizer,config=config,logger=initialize_overwatch(__name__),default_policy='auto_add')
  text=getattr(self.model.config,'text_config',self.model.config)
  self.model.config.hidden_size=text.hidden_size
  if prepared.action_token_range is not None:self._ACTION_TOKEN_MIN,self._ACTION_TOKEN_MAX=prepared.action_token_range
 def forward(self,**kwargs):
  with torch.autocast('cuda',dtype=torch.bfloat16):return self.model(**kwargs)
 def generate(self,**kwargs):
  with torch.autocast('cuda',dtype=torch.bfloat16):return self.model.generate(**kwargs)
 def build_qwenvl_inputs(self,images,instructions,solutions=None,**kwargs):
  if len(images)!=len(instructions):raise ValueError('Image/instruction batch mismatch')
  messages=[]
  for i,(imgs,instruction) in enumerate(zip(images,instructions)):
   data=self.config.datasets.get('vla_data',self.config.datasets.get('router_data',{}))
   prompt=str(data.get('CoT_prompt','{instruction}')).replace('{instruction}',instruction)
   content=[{'type':'image','image':im} for im in imgs]+[{'type':'text','text':prompt}]
   msg=[{'role':'user','content':content}]
   # A route predicted by the model may condition action inference. No labels are created.
   if solutions is not None:msg.append({'role':'assistant','content':[{'type':'text','text':solutions[i]}]})
   messages.append(msg)
  texts=[self.processor.apply_chat_template(m,tokenize=False,add_generation_prompt=solutions is None) for m in messages]
  image_inputs,video_inputs=process_vision_info(messages)
  return self.processor(text=texts,images=image_inputs,videos=video_inputs,padding=True,return_tensors='pt').to(self.model.device)
