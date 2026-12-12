"""Integrated small-width SECE-Ω research engine.

This executable engine is the engineering reference, not the 2.02B flagship
parameter graph. It supports byte/glyph/acoustic-feature/AST inputs, persistent
caller-owned session state, bounded reasoning, self/interoception monitors and
a somatic feedback bus. External worlds and actuators are intentionally absent.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor,nn
from .contracts import SECEState
from .core.block import SECEBlock
from .core.wave_field import WaveState
from .core.emergency_attn import EmergencyAttentionState
from .core.plasticity import ChunkedOrthogonalPlasticity
from .reasoning.hamiltonian import RoutedHamiltonianAttractors
from .reasoning.sheaf_energy import AnchoredSheafEnergy
from .reasoning.exact_alu import exact_alu
from .reasoning.law_discovery import discover_polynomial_rule,verify_rule
from .workspace.efe_guard import select_safe_action
from .workspace.sleep_replay import guarded_consolidation,ReplayBuffer,ReplayRecord
from .perception.multimodal import MultimodalPerception
from .perception.byte_patcher import EntropyWeightedBytePatcher,EntropyBytePatchOutput
from .workspace.interoception import InteroceptionEngine,InteroceptionOutput
from .workspace.self_model import RecursiveSelfModel,SelfModelOutput
from .workspace.somatic_bus import SomaticNeuromodulatoryBus,SomaticControl
from .workspace.anw import AutonomousNeuralWorkspace,ANWOutput
from .workspace.landmark_vault import SparseLandmarkVault
from .workspace.hawkes_memory import PowerLawHawkesMemory,MemoryEvent
from .workspace.homeostasis import ou_time_jump
from .workspace.world_curiosity import PredictiveWorldModel
from .workspace.tom_friend import update_hypothesis_beliefs
from .silicon.quant_5sym import (FiveSymbolLinear,convert_to_five_symbol_linears,
                                 set_five_symbol_schedule)

@dataclass
class SECEOutput:
    logits:Tensor
    mtp_logits:tuple[Tensor,...]
    hidden:Tensor
    state:SECEState
    sheaf_energy:Tensor
    thought_energy:Tensor
    selected_banks:Tensor
    interoception:InteroceptionOutput
    self_model:SelfModelOutput
    somatic:SomaticControl
    anw:ANWOutput
    byte_patch:EntropyBytePatchOutput
    landmark_context:Tensor
    world_prediction:dict|None

class SECEOmegaEngine(nn.Module):
    """Small-width unified model with explicit, isolated session state."""
    def __init__(self,vocab_size:int=256,d_model:int=128,layers:int=4,*,modes:int=4,
                 attractor_banks:int=8,attractors_per_bank:int=16,top_k_banks:int=2,
                 emergency_layers:tuple[int,...]=(6,12,18,24),acoustic_features:int=80,
                 emergency_heads:int|None=None,emergency_kv_heads:int|None=None,
                 emergency_window:int=256,enable_glyph:bool=True,
                 enable_acoustic:bool=True,enable_ast:bool=True,somatic_neutral:bool=True):
        super().__init__()
        if vocab_size!=256 or d_model<=0 or d_model%8 or layers<=0:
            raise ValueError("byte model requires vocab_size=256, positive layers and d_model multiple of 8")
        # The executable reference is intentionally capped. Use
        # SECEApexShapeGraph(device="meta") for the 2B shape ledger; never
        # accidentally allocate flagship attractor tensors on a T4/CPU.
        dense_budget=5*layers*d_model*d_model
        attractor_budget=layers*attractor_banks*attractors_per_bank*d_model
        if dense_budget>20_000_000 or attractor_budget>10_000_000:
            raise ValueError("requested dimensions exceed the small-engine safety cap; use SECEApexShapeGraph for flagship shape validation")
        if emergency_heads is None:
            emergency_heads=16 if d_model%16==0 else 8
        if emergency_kv_heads is None:
            emergency_kv_heads=emergency_heads//4
        if (emergency_heads<=0 or emergency_kv_heads<=0 or d_model%emergency_heads or
            emergency_heads%emergency_kv_heads or emergency_heads//emergency_kv_heads!=4):
            raise ValueError("emergency attention must use a four-query-heads-per-KV-head GQA layout")
        if emergency_window<=0:
            raise ValueError("emergency_window must be positive")
        self.emergency_heads,self.emergency_kv_heads=emergency_heads,emergency_kv_heads
        self.emergency_window=emergency_window
        self.vocab_size,self.d_model,self.layers=vocab_size,d_model,layers
        self.somatic_neutral=bool(somatic_neutral)
        self.byte_embedding=nn.Embedding(vocab_size,d_model)
        self.byte_patcher=EntropyWeightedBytePatcher()
        self.perception=MultimodalPerception(d_model,acoustic_features,
                                             enable_glyph=enable_glyph,
                                             enable_acoustic=enable_acoustic,
                                             enable_ast=enable_ast)
        self.blocks=nn.ModuleList([
            SECEBlock(d_model,modes=modes,use_emergency_attention=(i+1 in emergency_layers),
                      use_cognitive_fusion=((i+1)%4==0),emergency_heads=emergency_heads,
                      emergency_kv_heads=emergency_kv_heads,emergency_window=emergency_window)
            for i in range(layers)
        ])
        self.fast_memory=ChunkedOrthogonalPlasticity(d_model,d_model)
        self.memory_gate=nn.Parameter(torch.tensor(0.0))
        # Each fast layer owns its routed attractor bank; cognitive fusion is
        # placed exactly at L4, L8, ... for the 3:1 macro-block schedule.
        self.attractors=nn.ModuleList([
            RoutedHamiltonianAttractors(d_model,attractor_banks,attractors_per_bank,top_k_banks)
            for _ in range(layers)
        ])
        self.thought_projection=nn.ModuleList([nn.Linear(d_model,d_model) for _ in range(layers)])
        self.norm=nn.LayerNorm(d_model)
        self.output=nn.Linear(d_model,vocab_size)
        self.mtp_heads=nn.ModuleList([nn.Linear(d_model,vocab_size) for _ in range(4)])
        self.workspace_gate=nn.Parameter(torch.tensor(0.1))
        self.schema_gate=nn.Parameter(torch.tensor(0.0))
        self.landmark_projection=nn.Linear(d_model,d_model,bias=False)
        self.landmark_gate=nn.Parameter(torch.tensor(0.1))
        self.interoception_engine=InteroceptionEngine()
        self.self_model_engine=RecursiveSelfModel(d_model)
        self.somatic_bus=SomaticNeuromodulatoryBus()
        self.anw=AutonomousNeuralWorkspace(d_model,specialists=4)
        # World actions are caller-supplied latent controls. The model does not
        # execute an external environment or invent an outcome observation.
        self.world_model=PredictiveWorldModel(d_model,d_model,d_model)
        # Convert all forward-called Linear leaves to STE-capable five-symbol
        # layers. The schedule is disabled until Stage-1 training opts in.
        self.quantized_linear_count=convert_to_five_symbol_linears(self,group_size=64)

    def parameter_count(self)->int:
        return sum(p.numel() for p in self.parameters())

    def set_somatic_mode(self,enabled:bool)->None:
        """Enable dynamic control proxies after a stable Stage-1 training phase."""
        self.somatic_neutral=not bool(enabled)

    def set_quantization_schedule(self,step:int,total_steps:int,*,enabled:bool=True,
                                  anneal_fraction:float=0.1)->int:
        """Apply the same soft-to-hard five-symbol schedule to all Linear leaves."""
        return set_five_symbol_schedule(self,step,total_steps,enabled=enabled,
                                         anneal_fraction=anneal_fraction)

    @torch.no_grad()
    def prepare_pair_lut_inference(self)->dict:
        """Export every quantized Linear to the portable integer pair-LUT path.

        Call model.eval() first. This prepares all forward-called Linear modules;
        custom fused T-MAC kernels are not implied by this CPU/PyTorch reference.
        """
        if self.training:
            raise RuntimeError("call eval() before preparing pair-LUT inference")
        reports=[]
        for module in self.modules():
            if isinstance(module,FiveSymbolLinear):
                reports.append(module.prepare_pair_lut())
        if not reports:
            raise RuntimeError("the model contains no FiveSymbolLinear modules")
        return {
            "linear_modules":len(reports),
            "weight_codes":sum(report["weight_codes"] for report in reports),
            "scale_count":sum(report["scale_count"] for report in reports),
            "pair_lut_reference":"portable PyTorch integer pair-LUT",
            "custom_tmac_kernel":False,
        }

    @torch.no_grad()
    def set_pair_lut_inference(self,enabled:bool=True)->int:
        """Switch prepared FiveSymbolLinear layers to/from the pair-LUT reference."""
        count=0
        for module in self.modules():
            if isinstance(module,FiveSymbolLinear):
                module.set_pair_lut_enabled(enabled)
                count+=1
        return count

    def forward(self,byte_ids:Tensor,state:SECEState|None=None,*,streaming:bool=False,
                think_steps:int|None=None,glyph_pixels:Tensor|None=None,
                acoustic_features:Tensor|None=None,ast_node_types:Tensor|None=None,
                ast_edge_index:Tensor|None=None,ast_label_byte_ids:Tensor|None=None,
                risk_input:Tensor|None=None,correctness_target:Tensor|None=None,
                current_time:float|None=None,elapsed_seconds:float=0.0,
                world_action:Tensor|None=None,next_observation_target:Tensor|None=None)->SECEOutput:
        if byte_ids.ndim!=2 or byte_ids.shape[1]==0:
            raise ValueError("byte_ids must have non-empty shape [batch,time]")
        if byte_ids.dtype not in (torch.uint8,torch.int8,torch.int16,torch.int32,torch.int64):
            raise TypeError("byte_ids must be integer byte IDs")
        if bool(((byte_ids<0)|(byte_ids>255)).any()):
            raise ValueError("byte_ids must be in [0,255]")
        state=state or SECEState()
        previous_self=state.workspace.self_state
        previous_anw=state.workspace.anw_workspace
        previous_free=state.workspace.free_energy

        byte_patch=self.byte_patcher(byte_ids)
        base=self.byte_embedding(byte_ids.long())*byte_patch.slot_weights.to(self.byte_embedding.weight.dtype).unsqueeze(-1)
        x=self.perception(base,glyph_pixels=glyph_pixels,acoustic_features=acoustic_features,
                          ast_node_types=ast_node_types,ast_edge_index=ast_edge_index,
                          ast_label_byte_ids=ast_label_byte_ids)
        session_weight=state.workspace.fast_weights
        if session_weight is None:
            session_weight=torch.zeros(self.d_model,self.d_model,device=x.device,dtype=torch.float32)
        if tuple(session_weight.shape)!=(self.d_model,self.d_model):
            raise ValueError("session fast-weight matrix has incompatible shape")
        session_weight=session_weight.to(device=x.device,dtype=torch.float32)
        pooled_layers=[]
        next_reals=[];next_imags=[]
        next_attention_keys={};next_attention_values={}
        old_real,old_imag=state.workspace.wave_real,state.workspace.wave_imag
        old_attention_keys=state.workspace.attention_keys
        old_attention_values=state.workspace.attention_values
        for i,block in enumerate(self.blocks):
            previous=None
            if streaming and old_real is not None and old_imag is not None:
                if old_real.shape[1]!=self.layers or old_imag.shape!=old_real.shape:
                    raise ValueError("saved recurrent state has incompatible layer shape")
                previous=WaveState(old_real[:,i],old_imag[:,i])
            attention_state=None
            layer_id=str(i)
            if streaming and block.emergency_attention is not None:
                previous_keys=old_attention_keys.get(layer_id)
                previous_values=old_attention_values.get(layer_id)
                if (previous_keys is None)!=(previous_values is None):
                    raise ValueError("saved GQA cache is missing its matching key or value tensor")
                if previous_keys is not None:
                    attention_state=EmergencyAttentionState(previous_keys,previous_values)
            x,next_state,next_attention_state=block(
                x,previous,streaming=streaming,fast_weight=session_weight,
                attention_state=attention_state,return_attention_state=True)
            if streaming:
                next_reals.append(next_state.real);next_imags.append(next_state.imag)
                if next_attention_state is not None:
                    next_attention_keys[layer_id]=next_attention_state.keys
                    next_attention_values[layer_id]=next_attention_state.values
            if not block.use_cognitive_fusion:
                old_steps=state.workspace.neuromodulators.get("think_steps")
                if think_steps is not None:
                    steps=int(think_steps)
                elif old_steps is not None:
                    steps=max(1,min(8,int(old_steps.float().mean().item())))
                else:
                    steps=3
                thought=self.attractors[i](x.mean(dim=1),steps=steps)
                x=self.norm(x+self.thought_projection[i](thought.state).unsqueeze(1))
            pooled_layers.append(x.mean(dim=1))
        if streaming:
            state.workspace.wave_real=torch.stack(next_reals,dim=1)
            state.workspace.wave_imag=torch.stack(next_imags,dim=1)
            state.workspace.attention_keys=next_attention_keys
            state.workspace.attention_values=next_attention_values
        else:
            state.workspace.wave_real=None;state.workspace.wave_imag=None
            state.workspace.attention_keys={}
            state.workspace.attention_values={}

        memory=self.fast_memory(x.reshape(-1,self.d_model),session_weight).reshape_as(x)
        state.workspace.fast_weights=session_weight.detach()
        x=x+torch.tanh(self.memory_gate)*memory

        retrieval_query=x.mean(dim=1)
        landmark_context=self._read_landmark_context(retrieval_query,state,current_time)
        x=x+torch.tanh(self.landmark_gate)*landmark_context[:,None,:]
        preliminary=self.output(self.norm(x))
        probs=torch.softmax(preliminary.float(),dim=-1)
        entropy=-(probs*probs.clamp_min(1e-9).log()).sum(-1).mean(-1)
        summary=x.mean(dim=1)
        if (world_action is None)!=(next_observation_target is None):
            raise ValueError("world_action and next_observation_target must be supplied together")
        world_prediction=None
        if world_action is not None:
            world_prediction=self.world_model(summary,world_action.to(summary),
                                               next_observation_target.to(summary))
        if previous_self is None:
            prediction_error=torch.zeros(summary.shape[0],device=x.device,dtype=summary.dtype)
        else:
            prediction_error=(summary-previous_self.to(summary)).square().mean(-1).sqrt()
        risk=torch.zeros_like(prediction_error) if risk_input is None else risk_input.to(prediction_error).reshape_as(prediction_error).clamp_min(0)

        sections=torch.stack(pooled_layers,dim=1)
        src=torch.arange(max(0,self.layers-1),device=sections.device)
        dst=src+1
        identity=torch.eye(self.d_model,device=sections.device,dtype=sections.dtype).repeat(src.numel(),1,1)
        verifier=AnchoredSheafEnergy(src,dst,identity,identity)
        sheaf=verifier(sections)
        integrity=sheaf.energy
        intero=self.interoception_engine(prediction_error,integrity,risk,previous_free)
        language_curiosity=torch.tanh(entropy/(torch.tensor(float(self.vocab_size),device=x.device).log()))
        curiosity=language_curiosity if world_prediction is None else torch.tanh(world_prediction["curiosity"])
        somatic=self.somatic_bus(intero.valence,curiosity,intero.fear_proxy,integrity,
                                 neutral=self.somatic_neutral)
        self_output=self.self_model_engine(summary,previous_self,prediction_error,integrity,
                                           intero.valence,risk,entropy,correctness_target)
        proposals=torch.stack((summary,memory.mean(dim=1),thought.state,self_output.state),dim=1)
        anw=self.anw(proposals,previous_anw,self_output.uncertainty,risk,intero.free_energy)
        x=x+torch.tanh(self.workspace_gate)*anw.workspace[:,None,:]
        schema=self_output.attention_schema
        x=x+torch.tanh(self.schema_gate)*schema[:,None,:]*x
        hidden=self.norm(x)
        logits=self.output(hidden)
        mtp=tuple(head(hidden) for head in self.mtp_heads)

        state.workspace.self_state=self_output.state.detach()
        state.workspace.anw_workspace=anw.workspace.detach()
        state.workspace.attention_schema=schema.detach()
        state.workspace.free_energy=intero.free_energy.detach()
        prior_homeostasis=state.workspace.homeostasis
        if prior_homeostasis is None:
            prior_homeostasis=torch.zeros_like(intero.valence)
        else:
            prior_homeostasis=prior_homeostasis.to(device=intero.valence.device,dtype=intero.valence.dtype)
        homeostasis=ou_time_jump(prior_homeostasis,elapsed_seconds,theta=0.05)+0.1*intero.valence
        state.workspace.homeostasis=homeostasis.detach()
        state.workspace.valence=intero.valence.detach()
        state.workspace.neuromodulators={
            "dopamine":somatic.dopamine.detach(),
            "norepinephrine":somatic.norepinephrine.detach(),
            "serotonin":somatic.serotonin.detach(),
            "cortisol":somatic.cortisol.detach(),
            "plasticity_gain":somatic.plasticity_gain.detach(),
            "friction":somatic.friction.detach(),
            "think_steps":somatic.think_steps.detach(),
            "salience_threshold":somatic.salience_threshold.detach(),
            "freeze_writes":somatic.freeze_writes.detach(),
        }
        state.workspace.step+=1
        state.workspace.diagnostics.update({
            "parameter_count":self.parameter_count(),
            "mean_byte_entropy":byte_patch.entropy.mean().detach(),
            "mean_byte_surprisal":byte_patch.surprisal.mean().detach(),
            "mean_landmark_context_norm":landmark_context.norm(dim=-1).mean().detach(),
            "world_prediction_loss":None if world_prediction is None else world_prediction["loss"].detach(),
            "world_model_curiosity":None if world_prediction is None else world_prediction["curiosity"].mean().detach(),
            "thought_steps":thought.steps_used.detach(),
            "sheaf_consistent":sheaf.consistent.detach(),
            "anw_continue_probability":anw.continue_probability.detach(),
            "anw_answer_probability":anw.answer_probability.detach(),
            "anw_abstain_probability":anw.abstain_probability.detach(),
            "confidence":self_output.confidence.detach(),
        })
        return SECEOutput(logits,mtp,hidden,state,sheaf.energy,thought.energy,
                          thought.selected_banks,intero,self_output,somatic,anw,byte_patch,
                          landmark_context,world_prediction)

    @torch.no_grad()
    def remember_exact(self,payload:bytes|str,key:Tensor,state:SECEState,*,timestamp:float,
                       confidence:float=1.0,source:str="user")->int:
        """Store an exact source payload and a timestamped salience event in this session."""
        if isinstance(payload,str):
            payload=payload.encode("utf-8")
        if not isinstance(payload,(bytes,bytearray)):
            raise TypeError("payload must be bytes or UTF-8 text")
        if not torch.isfinite(torch.tensor(float(timestamp))):
            raise ValueError("timestamp must be finite")
        if not 0.0<=confidence<=1.0:
            raise ValueError("confidence must be in [0,1]")
        previous_events=state.workspace.hawkes_memory
        if previous_events is not None and previous_events.events and timestamp<previous_events.events[-1].timestamp:
            raise ValueError("timestamp must not precede the last session event")
        key=key.detach().reshape(-1).float()
        if key.numel()!=self.d_model:
            raise ValueError("landmark key must match d_model")
        if state.workspace.landmark_vault is None:
            state.workspace.landmark_vault=SparseLandmarkVault()
        if state.workspace.hawkes_memory is None:
            state.workspace.hawkes_memory=PowerLawHawkesMemory()
        record_id=state.workspace.landmark_vault.store(
            key,bytes(payload),timestamp=timestamp,confidence=confidence,source=source)
        event=MemoryEvent(timestamp,float(confidence),tuple(float(v) for v in key.cpu()),source)
        state.workspace.hawkes_memory.add(event)
        state.workspace.episodic_records.append({
            "record_id":record_id,"timestamp":float(timestamp),"source":source,
            "payload_sha256":state.workspace.landmark_vault._records[-1].sha256
        })
        state.workspace.diagnostics["last_landmark_timestamp"]=float(timestamp)
        return record_id

    @torch.no_grad()
    def retrieve_exact(self,query:Tensor,state:SECEState,*,current_time:float|None=None,
                       top_k:int=8)->list[tuple[bytes,float]]:
        """Return canonical exact payload bytes; vector keys only select candidates."""
        vault=state.workspace.landmark_vault
        if vault is None:
            return []
        now=float(current_time if current_time is not None else
                  state.workspace.diagnostics.get("last_landmark_timestamp",0.0))
        return [(record.payload,score) for record,score in
                vault.retrieve(query.detach().float(),now,top_k=top_k)]

    def _encode_payload_summary(self,payload:bytes,device)->Tensor:
        if not payload:
            return self.byte_embedding.weight.new_zeros((self.d_model,),device=device)
        ids=torch.tensor(list(payload),device=device,dtype=torch.long)
        total=self.byte_embedding.weight.new_zeros((self.d_model,),device=device)
        count=0
        # Chunked by payload blocks, never materialize the entire [bytes,d_model] table.
        for start in range(0,ids.numel(),4096):
            chunk=ids[start:start+4096]
            total=total+self.byte_embedding(chunk).sum(dim=0)
            count+=chunk.numel()
        return total/max(count,1)

    def _read_landmark_context(self,queries:Tensor,state:SECEState,current_time:float|None)->Tensor:
        batch=queries.shape[0]
        vault=state.workspace.landmark_vault
        if vault is None or len(vault)==0:
            return queries.new_zeros((batch,self.d_model))
        now=float(current_time if current_time is not None else
                  state.workspace.diagnostics.get("last_landmark_timestamp",0.0))
        contexts=[]
        events=state.workspace.hawkes_memory
        for query in queries:
            ranked={}
            # Event-memory scores provide a power-law recency/importance prior.
            # The vault remains the source of canonical exact bytes.
            if events is not None:
                for event,event_score in events.retrieve(query.detach().float(),now,top_k=8):
                    event_key=torch.tensor(event.vector,device=queries.device,dtype=torch.float32)
                    for record,vault_score in vault.retrieve(event_key,now,top_k=1,min_score=0.0):
                        ranked[record.record_id]=(record,max(float(event_score),0.0)+max(float(vault_score),0.0))
            # Fallback for records restored from a vault without matching events.
            for record,vault_score in vault.retrieve(query.detach().float(),now,top_k=8,min_score=0.0):
                previous=ranked.get(record.record_id,(record,0.0))[1]
                ranked[record.record_id]=(record,max(previous,float(vault_score)))
            matches=sorted(ranked.values(),key=lambda pair:pair[1],reverse=True)[:8]
            if not matches:
                contexts.append(queries.new_zeros((self.d_model,)))
                continue
            vectors=torch.stack([self._encode_payload_summary(record.payload,queries.device) for record,_ in matches])
            scores=torch.tensor([score for _,score in matches],device=queries.device,dtype=queries.dtype)
            weights=torch.softmax(scores,dim=0)
            contexts.append((vectors.to(queries.dtype)*weights[:,None]).sum(dim=0))
        return self.landmark_projection(torch.stack(contexts,dim=0))

    @torch.no_grad()
    def learn_associations(self,keys:Tensor,values:Tensor,state:SECEState):
        """Update only this session's fast weights; honor Cortisol write freeze."""
        current=state.workspace.fast_weights
        if current is None:
            current=torch.zeros(self.d_model,self.d_model,device=keys.device,dtype=torch.float32)
        freeze=state.workspace.neuromodulators.get("freeze_writes")
        if freeze is not None and bool(freeze.any()):
            raise RuntimeError("session plasticity writes are frozen by the integrity shield")
        gain=state.workspace.neuromodulators.get("plasticity_gain")
        lr=self.fast_memory.learning_rate if gain is None else float(gain.float().mean().item())
        report,updated=self.fast_memory.functional_update(
            keys,values,current,protected_basis=state.workspace.protected_basis,learning_rate=lr)
        state.workspace.fast_weights=updated
        return report

    def predict_counterfactual(self,observation:Tensor,interventions:Tensor)->Tensor:
        """Predict latent outcomes under caller-supplied actions; no environment executes them."""
        return self.world_model.counterfactual_predict(observation,interventions)

    @torch.no_grad()
    def update_world_target(self,momentum:float=0.99)->None:
        self.world_model.update_target(momentum)

    @staticmethod
    def exact_arithmetic(operation:str,left:int|float,right:int|float):
        """Run supported rational ALU operations without evaluating source text."""
        return exact_alu(operation,left,right)

    @staticmethod
    def discover_exact_rule(values,*,max_degree:int=4):
        """Fit a short exact finite-difference rule from supplied observations."""
        return discover_polynomial_rule(values,max_degree=max_degree)

    @staticmethod
    def verify_exact_rule(rule,observations)->bool:
        return verify_rule(rule,observations)

    @staticmethod
    def select_safe_action(utilities,risks,ambiguities,allowed_actions,**kwargs):
        """Score candidate actions; the model does not execute selected actions."""
        return select_safe_action(utilities,risks,ambiguities,allowed_actions,**kwargs)

    @staticmethod
    def guarded_sleep_consolidation(model:nn.Module,update,anchor_metric,*,max_degradation:float=0.0):
        """Apply a proposed consolidation update only if the anchor metric is preserved."""
        return guarded_consolidation(model,update,anchor_metric,max_degradation=max_degradation)

    @torch.no_grad()
    def remember_replay(self,payload:bytes|bytearray,source:str,state:SECEState,*,
                        timestamp:float,capacity:int=10000)->ReplayRecord:
        """Append a bounded checksummed episode record to this caller-owned session."""
        if state.workspace.replay_buffer is None:
            state.workspace.replay_buffer=ReplayBuffer(capacity)
        buffer=state.workspace.replay_buffer
        buffer.add(payload,source,timestamp)
        record=buffer.records[-1]
        state.workspace.diagnostics["replay_records"]=len(buffer.records)
        return record

    @torch.no_grad()
    def verified_replay_records(self,state:SECEState)->list[ReplayRecord]:
        """Return only replay records whose content hashes remain valid."""
        buffer=state.workspace.replay_buffer
        return [] if buffer is None else buffer.verified_records()

    @torch.no_grad()
    def update_social_beliefs(self,state:SECEState,evidence_log_likelihood:dict[str,float],
                              prior:dict[str,float]|None=None)->dict[str,float]:
        """Update evidence-weighted hypotheses; user assertions are not treated as proof."""
        baseline=prior or state.workspace.user_belief
        if not baseline:
            baseline={key:1.0 for key in evidence_log_likelihood}
        posterior=update_hypothesis_beliefs(baseline,evidence_log_likelihood)
        state.workspace.user_belief=posterior
        return posterior

    @torch.no_grad()
    def set_protected_core(self,basis:Tensor,state:SECEState|None=None):
        """Set an orthonormal protected basis globally or for one session."""
        q,_=torch.linalg.qr(basis.float(),mode="reduced")
        if state is None:
            self.fast_memory.set_protected_basis(q)
        else:
            state.workspace.protected_basis=q.detach().clone()

    @torch.no_grad()
    def set_emergency_attention_alpha(self,alpha:float)->int:
        """Apply the bridge homotopy alpha to every configured GQA bridge."""
        count=0
        for block in self.blocks:
            if block.emergency_attention is not None:
                block.emergency_attention.set_gate(alpha)
                count+=1
        return count

    @torch.no_grad()
    def detach_emergency_attention(self):
        for block in self.blocks:
            if block.emergency_attention is not None:
                block.emergency_attention.detach_bridge()
