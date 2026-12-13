





from __future__ import annotations
from math import radians
from pathlib import Path
import re

PACE = {
    'BL_hip_joint':(.01044574473053217,3.8202548027038574,.18962432444095612),
    'BR_hip_joint':(.008755254559218884,3.7581725120544434,.21538324654102325),
    'FL_hip_joint':(.18318599462509155,3.386420488357544,.2904704809188843),
    'FR_hip_joint':(.18424437940120697,3.3675174713134766,.305965393781662),
    'BL_thigh_joint':(.025661615654826164,3.705676555633545,.1874643862247467),
    'BR_thigh_joint':(.021795816719532013,3.6431236267089844,.3578033149242401),
    'FL_thigh_joint':(.17949241399765015,3.2866342067718506,.2670653760433197),
    'FR_thigh_joint':(.18841350078582764,3.348363161087036,.2235216349363327),
    'BL_calf_joint':(.08945734798908234,4.202111721038818,.3644559979438782),
    'BR_calf_joint':(.09226228296756744,4.0753021240234375,.26165926456451416),
    'FL_calf_joint':(.15552282333374023,4.019464015960693,.26507920026779175),
    'FR_calf_joint':(.15473411977291107,4.282803058624268,.3059982657432556),
}
EXPECTED_DR = {
    'enabled':True,
    'friction_range':[0.5,1.25],
    'restitution_range':[0.0,0.2],
    'base_mass_scale':[0.85,1.15],
    'base_com_m':{'x':[-.05,.05],'y':[-.05,.05],'z':[-.03,.03]},
    'joint_reset_scale':[0.5,1.5],
    'push_interval_s':[10.0,15.0],
    'push_velocity_m_s':1.0,
    'force_obs_scale':0.0333,
    'external_force':{'enabled':True,'x':[-30.0,30.0],'y':[-30.0,30.0],'z':[-30.0,30.0],
                      'zero_probability':0.3,'resample_interval_s':[4.0,8.0]},
}
CALF = {
    'BL_calf_joint':((0.0,1.4),(-8.52,76.98)),
    'BR_calf_joint':((-1.4,0.0),(-74.55,6.55)),
    'FL_calf_joint':((0.0,1.4),(-14.92,75.39)),
    'FR_calf_joint':((-1.4,0.0),(-73.82,8.52)),
}

def _near(a,b,tol=1e-6):
    try:
        return abs(float(a)-float(b)) <= tol
    except (ValueError, TypeError):
        return False


def verify_quadruped_pace_dr_transfer(ckpt, cfg, h):
    saved = ckpt.get('config')
    if not isinstance(saved,dict):
        raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED checkpoint lacks saved configuration')
    old_r, new_r = saved.get('robot',{}), cfg.get('robot',{})
    order = new_r.get('joint_order')
    if (not isinstance(order,list) or len(order)!=12 or set(order)!=set(PACE)
            or ckpt.get('joint_order')!=order or old_r.get('joint_order')!=order
            or h.get('joint_order')!=order):
        raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED joint identity/order changed')
    
    metadata={'profile','wandb','checkpoint'}
    for section in set(saved)|set(cfg):
        if section in {'robot','domain_randomization'}|metadata:
            continue
        if saved.get(section)!=cfg.get(section):
            raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED '+section+' differs (not an allowed transfer)')
    if cfg.get('domain_randomization')!=EXPECTED_DR:
        raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED current DR is not the requested Quadruped profile')
    old_dr=saved.get('domain_randomization',{})
    if not isinstance(old_dr,dict):
        raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED invalid saved DR')
    
    
    
    known_prior_keys=set(EXPECTED_DR)|{'profile','added_mass_range_kg','pace_actuator'}
    if set(old_dr)-known_prior_keys:
        raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED unexpected saved DR keys: '
                         +str(sorted(set(old_dr)-known_prior_keys)))
    if old_dr.get('enabled') is not True:
        raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED old DR was disabled')
    if old_dr.get('friction_range') not in ([.2,1.25],[.5,1.25]):
        raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED unexpected saved ground friction range')
    if old_dr.get('push_velocity_m_s') not in (.5,1.0):
        raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED unexpected saved push strength')
    
    permitted_robot={'physical_model','joint_lower','joint_upper','crouch_q','usd'}
    for key in set(old_r)|set(new_r):
        if key not in permitted_robot and old_r.get(key)!=new_r.get(key):
            raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED robot.'+key+' differs')
    op,np=old_r.get('physical_model',{}),new_r.get('physical_model',{})
    if set(op)!=set(np):
        raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED physical_model keyset differs')
    allowed_phys={'armature','viscous_friction','friction','command_delay_physics_steps'}
    for key in op:
        if key not in allowed_phys and op[key]!=np[key]:
            raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED physical_model.'+key+' differs')
    for param,offset in [('armature',0),('viscous_friction',1),('friction',2)]:
        val=np.get(param)
        if not isinstance(val,dict) or set(val)!=set(order):
            raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED invalid PACE '+param)
        for joint in order:
            if not _near(val[joint],PACE[joint][offset],1e-7):
                raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED incorrect PACE '+param+'.'+joint)
    if list(np.get('command_delay_physics_steps',[]))!=[0,3]:
        raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED delay is not the chosen 0–3 physics-step range')
    
    for key in ('joint_lower','joint_upper','crouch_q'):
        if len(old_r.get(key,[]))!=12 or len(new_r.get(key,[]))!=12:
            raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED invalid '+key)
        for i,j in enumerate(order):
            if j not in CALF and not _near(old_r[key][i],new_r[key][i]):
                raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED non-calf '+key+' changed')
    calf_changed=any(old_r.get(k)!=new_r.get(k) for k in ('joint_lower','joint_upper','crouch_q'))
    if calf_changed:
        for j,(old_range,deg_range) in CALF.items():
            i=order.index(j)
            lo,hi=map(radians,deg_range)
            for k,idx in (('joint_lower',0),('joint_upper',1)):
                if not (_near(old_r[k][i],old_range[idx],2e-4)
                        and _near(new_r[k][i],(lo,hi)[idx],2e-4)):
                    raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED calf limits unexpected: '+j+'.'+k)
            expected_crouch=max(lo+radians(3),min(old_r['crouch_q'][i],hi-radians(3)))
            if not _near(new_r['crouch_q'][i],expected_crouch,2e-4):
                raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED calibrated crouch differs: '+j)
        overlay=new_r.get('usd','')
        if (not isinstance(overlay,str) or
                not re.fullmatch(r'usd_overrides/Quadruped_calf_limits_\d{8}_\d{6}\.usda',overlay) or
                not (Path(__file__).resolve().parent/overlay).is_file()):
            raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED calibrated USD override invalid')
    elif old_r.get('usd')!=new_r.get('usd'):
        raise ValueError('QUADRUPED_DR_TRANSFER_REFUSED USD changed without calibrated calf transfer')
    print('QUADRUPED_PACE_DR_TRANSFER_OK: checkpoint iteration='+str(ckpt.get('iteration'))
          +' | exact PACE, prior Quadruped DR (+ friction and push changes), '
          +'calf calibration only if validated; other training settings unchanged',flush=True)
