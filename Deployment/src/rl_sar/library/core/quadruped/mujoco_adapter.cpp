#include "mujoco_adapter.hpp"
#include <algorithm>
#include <cmath>
#include <ostream>
#include <stdexcept>
namespace quadruped {
namespace {
void Require(bool ok,const std::string& message) {if(!ok)throw std::runtime_error("Quadruped MuJoCo: "+message);}
Quaternion Multiply(const Quaternion&a,const Quaternion&b) {
 return {a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3],a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2],
 a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1],a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0]};
}
Quaternion Conjugate(Quaternion q) {for(int i=1;i<4;i++)q[i]=-q[i];return q;}
Vec3 Rotate(const Quaternion&q,const Vec3&v) {
 auto p=Multiply(Multiply(q,{0,v[0],v[1],v[2]}),Conjugate(q));return {p[1],p[2],p[3]};
}
}
int MujocoAdapter::Sensor(const std::string& name,int type,int dimension,int object_type,int object_id) const {
 int id=mj_name2id(m_,mjOBJ_SENSOR,name.c_str());Require(id>=0,"missing sensor "+name);
 Require(m_->sensor_type[id]==type && m_->sensor_dim[id]==dimension,"sensor type/dimension "+name);
 Require(m_->sensor_objtype[id]==object_type && m_->sensor_objid[id]==object_id,"sensor object "+name);
 int adr=m_->sensor_adr[id];Require(adr>=0&&adr+dimension<=m_->nsensordata,"sensor data bounds "+name);
 Require(m_->sensor_datatype[id]==(type==mjSENS_FRAMEQUAT?mjDATATYPE_QUATERNION:mjDATATYPE_REAL),"sensor datatype "+name);
 return adr;
}
MujocoAdapter::MujocoAdapter(const mjModel* model,const Config& c):m_(model),cfg_(c) {
 Require(m_ && m_->nu==12 && m_->njnt==13 && m_->nsensor==27 && m_->nsensordata==34,"expected 12 motors, 13 joints, 27 sensors and 34 data values");
 base_=mj_name2id(m_,mjOBJ_BODY,"base_link");site_=mj_name2id(m_,mjOBJ_SITE,"xsens_mti630_site");
 free_=mj_name2id(m_,mjOBJ_JOINT,"base_freejoint");
 Require(base_>=0&&site_>=0&&free_>=0,"missing base/IMU/free joint");
 Require(m_->jnt_type[free_]==mjJNT_FREE&&m_->jnt_bodyid[free_]==base_,"freejoint must belong to base_link");
 Require(m_->site_bodyid[site_]==base_,"IMU must be rigidly mounted on base_link");
 for(int k=0;k<4;k++) mounting_[k]=static_cast<float>(m_->site_quat[4*site_+k]);
 double norm=0;for(float v:mounting_)norm+=v*v;Require(std::abs(norm-1)<1e-5,"IMU mounting quaternion must be unit wxyz");
 gyro_=Sensor("xsens_mti630_gyro",mjSENS_GYRO,3,mjOBJ_SITE,site_);
 accel_=Sensor("xsens_mti630_accelerometer",mjSENS_ACCELEROMETER,3,mjOBJ_SITE,site_);
 quat_=Sensor("xsens_mti630_orientation",mjSENS_FRAMEQUAT,4,mjOBJ_SITE,site_);
 int qs=mj_name2id(m_,mjOBJ_SENSOR,"xsens_mti630_orientation");
 Require(m_->sensor_refid[qs]==-1,"orientation must be relative to world");
 for(int i=0;i<12;i++) {
  const auto& name=c.names[i];joint_[i]=mj_name2id(m_,mjOBJ_JOINT,name.c_str());
  Require(joint_[i]>=0&&m_->jnt_type[joint_[i]]==mjJNT_HINGE,"missing hinge "+name);
  position_[i]=Sensor(name+"_pos",mjSENS_JOINTPOS,1,mjOBJ_JOINT,joint_[i]);
  velocity_[i]=Sensor(name+"_vel",mjSENS_JOINTVEL,1,mjOBJ_JOINT,joint_[i]);
  int found=-1;
  for(int a=0;a<m_->nu;a++) if(m_->actuator_trntype[a]==mjTRN_JOINT && m_->actuator_trnid[2*a]==joint_[i]) {
   Require(found<0,"duplicate motor for "+name);found=a;
  }
  Require(found>=0,"missing motor for "+name);actuator_[i]=found;
  Require(m_->actuator_dyntype[found]==mjDYN_NONE&&m_->actuator_gaintype[found]==mjGAIN_FIXED&&
    m_->actuator_biastype[found]==mjBIAS_NONE&&std::abs(m_->actuator_gainprm[10*found]-1)<1e-12&&
    std::abs(m_->actuator_gear[6*found]-1)<1e-12,"requires torque motor with unity gear/gain, no embedded PD: "+name);
  for(int k=1;k<6;k++)Require(m_->actuator_gear[6*found+k]==0,"unexpected motor gear axis");
  Require(m_->actuator_ctrllimited[found]&&m_->actuator_ctrlrange[2*found]<=-c.effort[i]&&
    m_->actuator_ctrlrange[2*found+1]>=c.effort[i],"motor control range below trained envelope");
  Require(c.defaults[i]>=m_->jnt_range[2*joint_[i]]&&c.defaults[i]<=m_->jnt_range[2*joint_[i]+1],"default outside model joint limits");
 }
}
State MujocoAdapter::Read(const mjData* d) const {
 Require(d!=nullptr,"null data");State s;s.time=d->time;
 for(int i=0;i<12;i++) {s.position[i]=d->sensordata[position_[i]];s.velocity[i]=d->sensordata[velocity_[i]];}
 Quaternion site_to_world;Vec3 site_gyro;
 for(int i=0;i<4;i++)site_to_world[i]=d->sensordata[quat_+i];
 for(int i=0;i<3;i++)site_gyro[i]=d->sensordata[gyro_+i];
 s.orientation=Multiply(site_to_world,Conjugate(mounting_));s.gyro=Rotate(mounting_,site_gyro);
  
 for(int i=0;i<m_->nsensordata;i++)if(!std::isfinite(d->sensordata[i]))s.valid=false;
  
 double dot=0;for(int k=0;k<4;k++)dot+=s.orientation[k]*d->xquat[4*base_+k];
 if(std::abs(std::abs(dot)-1)>1e-4)s.valid=false;
 return s;
}
void MujocoAdapter::Write(mjData* d,const Output& out) const {
 mju_zero(d->ctrl,m_->nu);
 if(out.mode==Mode::Passive||out.mode==Mode::SafeStop)return;
 for(int i=0;i<12;i++)Require(std::isfinite(out.torque[i])&&std::abs(out.torque[i])<=cfg_.effort[i]+1e-4,"invalid controller torque");
  
 for(int i=0;i<12;i++)d->ctrl[actuator_[i]]=out.torque[i];
}
void MujocoAdapter::ResetPosture(mjData* d, bool crouch) const {
 mj_resetData(m_,d);
 int a=m_->jnt_qposadr[free_];d->qpos[a+2]=.4207;d->qpos[a+3]=1;
 for(int i=0;i<12;i++)d->qpos[m_->jnt_qposadr[joint_[i]]]=crouch?cfg_.crouch[i]:cfg_.defaults[i];
 mj_forward(m_,d);
  
 double lowest=1e9;
 for(const char* leg:{"FL","FR","BR","BL"}) {
  std::string name=std::string(leg)+"_foot_collision";
  int g=mj_name2id(m_,mjOBJ_GEOM,name.c_str());Require(g>=0&&m_->geom_type[g]==mjGEOM_SPHERE,"missing foot sphere");
  lowest=std::min(lowest,d->geom_xpos[3*g+2]-m_->geom_size[3*g]);
 }
 d->qpos[a+2]+=crouch ? .02-lowest : std::max(0.,.02-lowest);mj_forward(m_,d);mju_zero(d->ctrl,m_->nu);
}
void MujocoAdapter::Describe(std::ostream& o) const {
 o<<"Quadruped: "<<m_->nbody<<" bodies, "<<m_->njnt<<" joints, "<<m_->nu<<" torque motors; "<<m_->nsensor<<" sensors / "<<m_->nsensordata<<" values\n";
 o<<"Policy -> actuator: ";for(int a:actuator_)o<<a<<' ';o<<"\n";
 o<<"IMU gyro="<<gyro_<<" accel="<<accel_<<" quaternion="<<quat_<<" (wxyz); site->body=";
 for(auto v:mounting_)o<<v<<' ';o<<"\nNo torque sensors. Accelerometer excluded from projected gravity.\n";
 o<<"Asset dynamics retained: dt="<<m_->opt.timestep<<"; trained controller dt="<<cfg_.dt<<", policy dt="<<cfg_.dt*cfg_.decimation<<"\n";
 for(int i=0;i<12;i++) {int dof=m_->jnt_dofadr[joint_[i]];
  o<<cfg_.names[i]<<" sensor pos/vel="<<position_[i]<<'/'<<velocity_[i]
   <<" passive damping="<<m_->dof_damping[dof]<<" armature="<<m_->dof_armature[dof]<<" frictionloss="<<m_->dof_frictionloss[dof]
   <<" physical limits=["<<m_->jnt_range[2*joint_[i]]<<','<<m_->jnt_range[2*joint_[i]+1]<<"] target limits=["<<cfg_.lower[i]<<','<<cfg_.upper[i]<<"]\n";
 }
}
}
