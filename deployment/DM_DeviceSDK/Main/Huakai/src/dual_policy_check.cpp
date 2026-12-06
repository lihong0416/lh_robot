// Offline only: no ROS initialization, publisher, CAN socket or enable command.
#include "dual_onnx.hpp"
#include <iostream>
#include <limits>

static void require(bool value,const char* message) {
  if(!value) throw std::runtime_error(message);
}
int main(int argc,char** argv) {
  try {
    hy_dual::Gate g;
    g.joy_valid=g.b_alone=g.state_ready=g.motor_valid=true;
    g.feedback_age=.01; g.command_age=.01;
    require(!hy_dual::reject(g),"zero wheel gate");
    g.wheels={.5f,-.5f,.5f,-.5f};
    require(!hy_dual::reject(g),"inclusive +/-0.5 gate");
    for(int i=0;i<4;++i) {
      const float old=g.wheels[i];
      for(float v:{.5001f,-.5001f,std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity()}) {
        g.wheels[i]=v; require(hy_dual::reject(g),"each wheel must qualify");
      }
      g.wheels[i]=old;
    }
    for(double age:{-.1,.101,std::numeric_limits<double>::quiet_NaN()}) {
      auto bad=g; bad.feedback_age=age;require(hy_dual::reject(bad),"reject bad feedback age");
      bad=g;bad.command_age=age;require(hy_dual::reject(bad),"reject stale source command");
    }
    for(int k=0;k<6;++k){auto bad=g;
      if(k==0)bad.joy_valid=false;if(k==1)bad.b_alone=false;
      if(k==2)bad.state_ready=false;if(k==3)bad.motor_valid=false;
      if(k==4)bad.transitioning=true;if(k==5)bad.feedback_age=-1;
      require(hy_dual::reject(bad),"invalid gate rejected");
    }
    auto a=hy_dual::low_pose,b=hy_dual::high_pose;
    require(hy_dual::stand(a,b,0)==a,"stand starts at measured pose");
    const auto mid=hy_dual::stand(a,b,1.5),end=hy_dual::stand(a,b,3);
    for(int i=0;i<16;++i) {
      require(std::abs(mid[i]-(a[i]+b[i])*.5f)<1e-6,"stand halfway");
      require(std::abs(end[i]-b[i])<1e-6,"stand finishes in 3s");
    }
    require(hy_dual::stand(a,b,.02)!=a,"Y moves on first publish tick");
    require(hy_dual::blend(0)==0 && hy_dual::blend(.5)==.5f && hy_dual::blend(1)==1,"blend endpoints");
    std::cout<<"PASS: wheel-only gate, exact boundaries, stale/nonfinite rejection, immediate 3s stand, 1s blend\n";
    if(argc!=3) {std::cerr<<"usage: dual_policy_check low.onnx high.onnx\n";return 2;}
    hy_dual::PolicyBank bank;bank.load({argv[1],argv[2]});
    std::cout<<std::setprecision(9);
    for(int index:{0,1,0}) {
      std::array<float,57> obs{};
      for(int j=0;j<57;++j)obs[j]=float(j-28)*.005f;
      obs[5]=-1.f;
      std::array<float,570> history{};
      for(int h=0;h<10;++h)for(int j=0;j<57;++j)history[h*57+j]=obs[j]+float(h)*.001f;
      auto out=bank.run(index,obs,history);
      std::cout<<"MODEL "<<index;
      for(float x:out)std::cout<<" "<<x;
      std::cout<<"\n";
      bool rejected=false;obs[0]=std::numeric_limits<float>::quiet_NaN();
      try{bank.run(index,obs,history);}catch(const std::exception&){rejected=true;}
      require(rejected,"reject nonfinite observation before inference");
    }
    std::cout<<"PASS: both pinned policies and input/output ABI, prewarm, 0->1->0 inference, nonfinite rejection; NO hardware I/O\n";
    return 0;
  }catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;}
}
