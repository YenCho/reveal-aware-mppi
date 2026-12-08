// Shared dynamic-bicycle RK2 and bounded braking. No fast-math, no threads.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace {
struct Params {
    double m, iz, lf, lr, cf, cr, length, width, mu, gravity;
    double ax_min, ax_max, steering_max, rate_max, low_speed, integration_dt;
    double wheelbase, ff, rf, friction, front_limit, rear_limit;
    explicit Params(const double* p) {
        m=p[0]; iz=p[1]; lf=p[2]; lr=p[3]; cf=p[4]; cr=p[5];
        length=p[6]; width=p[7]; mu=p[8]; gravity=p[9]; ax_min=p[10];
        ax_max=p[11]; steering_max=p[12]; rate_max=p[13]; low_speed=p[14];
        integration_dt=p[15]; wheelbase=lf+lr; ff=lr/wheelbase; rf=lf/wheelbase;
        friction=mu*gravity; front_limit=mu*m*gravity*ff; rear_limit=mu*m*gravity*rf;
    }
};
inline double clip(double value, double lower, double upper) {
    return std::min(std::max(value, lower), upper);
}
inline bool finite(const double* z, size_t size) {
    for (size_t j=0;j<size;++j) if (!std::isfinite(z[j])) return false;
    return true;
}
inline void bounded(const Params& p,const double* z,const double* u,double dt,double* out) {
    out[0]=clip(u[0],p.ax_min,p.ax_max);
    const double rate=clip(u[1],-p.rate_max,p.rate_max);
    const double angle=clip(z[6],-p.steering_max,p.steering_max);
    out[1]=clip(rate,(-p.steering_max-angle)/dt,(p.steering_max-angle)/dt);
}
inline void project(const Params& p,double* z,const double* u) {
    z[3]=std::max(z[3],0.0); z[6]=clip(z[6],-p.steering_max,p.steering_max);
    if (z[3]<p.low_speed) {
        const double ax=clip(u[0],p.ax_min,p.ax_max);
        const double clipped_ax=clip(ax,-p.friction,p.friction);
        const double ay=std::sqrt(std::max(0.0,p.friction*p.friction-clipped_ax*clipped_ax));
        const double max_rate=ay/std::max(z[3],p.low_speed);
        const double rate=clip(z[3]*std::tan(z[6])/p.wheelbase,-max_rate,max_rate);
        z[4]=p.lr*rate; z[5]=rate;
    }
}
inline void derivative(const Params& p,const double* z,const double* u,double* rhs) {
    const double ax=clip(clip(u[0],p.ax_min,p.ax_max),-p.friction,p.friction);
    const double fxf=p.m*p.ff*ax, fxr=p.m*p.rf*ax;
    const double fl=std::sqrt(std::max(0.0,p.front_limit*p.front_limit-fxf*fxf));
    const double rl=std::sqrt(std::max(0.0,p.rear_limit*p.rear_limit-fxr*fxr));
    const double vx=std::max(z[3],0.0), denominator=std::max(vx,p.low_speed);
    const double delta=clip(z[6],-p.steering_max,p.steering_max);
    // NumPy evaluates this branch expression eagerly even at high speed. Do
    // not silently accept a finite result after an intermediate overflow.
    const double lateral=p.m*(vx*vx)*std::tan(delta)/p.wheelbase;
    if (!std::isfinite(lateral) || !std::isfinite(z[4]+p.lf*z[5])
        || !std::isfinite(z[4]-p.lr*z[5])) {
        std::fill(rhs,rhs+7,std::numeric_limits<double>::quiet_NaN()); return;
    }
    double fyf=p.cf*(delta-std::atan2(z[4]+p.lf*z[5],denominator));
    double fyr=p.cr*(-std::atan2(z[4]-p.lr*z[5],denominator));
    if (vx<p.low_speed) {
        fyf=p.ff*lateral; fyr=p.rf*lateral;
    }
    fyf=clip(fyf,-fl,fl); fyr=clip(fyr,-rl,rl);
    const double c=std::cos(z[6]), s=std::sin(z[6]);
    const double yc=std::cos(z[2]), ys=std::sin(z[2]);
    const double vy=z[4], r=z[5];
    rhs[0]=z[3]*yc-vy*ys; rhs[1]=z[3]*ys+vy*yc; rhs[2]=r;
    rhs[3]=(fxf*c-fyf*s+fxr)/p.m+r*vy;
    rhs[4]=(fyf*c+fxf*s+fyr)/p.m-r*z[3];
    rhs[5]=(p.lf*(fyf*c+fxf*s)-p.lr*fyr)/p.iz;
    rhs[6]=u[1];
    if (z[3]<p.low_speed) { rhs[3]=(fxf*c+fxr)/p.m; rhs[4]=0.0; rhs[5]=0.0; }
}
inline bool step(const Params& p,double* z,const double* u,double dt) {
    const size_t count=std::max<size_t>(1,static_cast<size_t>(std::ceil(dt/p.integration_dt-1e-12)));
    const double h=dt/count;
    for(size_t i=0;i<count;++i) {
        double a[2], rhs[7], middle[7];
        bounded(p,z,u,h,a); project(p,z,a); derivative(p,z,a,rhs);
        if (!finite(rhs,7)) return false;
        for(size_t j=0;j<7;++j) middle[j]=z[j]+0.5*h*rhs[j];
        if (!finite(middle,7)) return false;
        project(p,middle,a); derivative(p,middle,a,rhs);
        if (!finite(rhs,7)) return false;
        for(size_t j=0;j<7;++j) z[j]=z[j]+h*rhs[j];
        project(p,z,a);
        if (!finite(z,7)) return false;
    }
    return true;
}
inline bool stopped(const double* z,double speed,double yaw) {
    return finite(z,7)&&std::hypot(z[3],z[4])<=speed&&std::abs(z[5])<=yaw;
}
}
extern "C" int highway_cpu_abi() { return 1; }
extern "C" int highway_rollout(const double* parameters,const double* initial,
    const double* controls,size_t batch,size_t steps,double dt,double* states) {
    const Params p(parameters);
    for(size_t k=0;k<batch;++k) {
        double z[7]; std::copy(initial+k*7,initial+(k+1)*7,z);
        double* out=states+k*(steps+1)*7;
        std::copy(z,z+7,out);
        for(size_t t=0;t<steps;++t) {
            if(!step(p,z,controls+(k*steps+t)*2,dt)) return 1;
            std::copy(z,z+7,out+(t+1)*7);
        }
    }
    return 0;
}
extern "C" int highway_braking(const double* parameters,const double* initial,double dt,
    size_t steps_per_plan,size_t max_steps,double stop_speed,double stop_yaw,
    double* states,double* controls,size_t* count,int* is_stopped,int* at_rest) {
    const Params p(parameters); double z[7],held[2];
    std::copy(initial,initial+7,z); std::copy(z,z+7,states); *count=0;
    *is_stopped=stopped(z,stop_speed,stop_yaw); *at_rest=stopped(z,1e-8,1e-8);
    if(!finite(z,7)) return 0;
    for(size_t t=0;t<max_steps&&!*at_rest;++t) {
        if(t%steps_per_plan==0) {
            held[0]=p.ax_min;
            held[1]=clip(-z[6]/(dt*steps_per_plan),-p.rate_max,p.rate_max);
        }
        bounded(p,z,held,dt,controls+t*2);
        bool success=step(p,z,held,dt);
        if(!success) std::fill(z,z+7,std::numeric_limits<double>::quiet_NaN());
        std::copy(z,z+7,states+(t+1)*7); *count=t+1;
        *is_stopped=stopped(z,stop_speed,stop_yaw); *at_rest=stopped(z,1e-8,1e-8);
        if(!success) break;
    }
    return 0;
}
