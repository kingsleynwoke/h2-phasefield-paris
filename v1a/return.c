/* V1 quadrature kernel. Engineering shear on input, tensor shear in history.
   For principal elastic trial strains t and r=1.5*dg/Y, z=dev(sigma),
   m=mean(2mu*h(e)), e=t-r*z, z_i=(a_i*t_i-m)/(1+r*a_i).
   Sum z_i=0 eliminates m. The volumetric term uses the invariant trace. */
#include <math.h>
#include <stddef.h>
#define I3 for(int i=0;i<3;i++)
static const double E=207000., L=207000.*.3/(1.3*.4), M=207000./1.3;
typedef struct { double r,dr,Y,q,m,z[3],w[3],a[3],zm[3],dm,fp; } Point;
static double local(Point *b, double *t, double g, double p, double Y0, double by, double dg){
    double h=1.+E*(p+dg)/Y0;
    b->Y=Y0*by*pow(h,.14);
    double yp=b->Y*.14*E/(Y0*h);
    b->r=1.5*dg/b->Y;
    b->dr=(1.5-b->r*yp)/b->Y;
    double m=0.,den=0.;
    int settled=0;
    for(int pass=0;pass<6;pass++){
        double num=0.; den=0.;
        I3 {
            b->a[i]=M*((t[i]+b->r*m>=0.)?g:1.);
            b->w[i]=1./(1.+b->r*b->a[i]);
            num+=b->a[i]*b->w[i]*t[i]; den+=b->w[i];
        }
        m=num/den; settled=1;
        I3 if((t[i]+b->r*m>=0.?M*g:M)!=b->a[i]) settled=0;
        if(settled) break;
    }
    if(!settled) return NAN;
    b->m=m; b->dm=0.; double sum=0.;
    I3 {
        b->z[i]=(b->a[i]*t[i]-m)*b->w[i];
        sum+=b->z[i]*b->z[i];
        b->dm-=b->a[i]*b->w[i]*b->z[i]/den;
    }
    b->q=sqrt(1.5*sum);
    b->fp=-yp;
    I3 {
        b->zm[i]=-b->w[i]*(b->a[i]*b->z[i]+b->dm);
        if(b->q>0.) b->fp+=1.5*b->dr*b->z[i]*b->zm[i]/b->q;
    }
    return b->q-b->Y;
}
static void rotate(double *v,double *s,double c,double sn){
    v[0]=.5*(s[0]+s[1]+c*(s[0]-s[1]));
    v[1]=.5*(s[0]+s[1]-c*(s[0]-s[1]));
    v[2]=s[2]; v[3]=.5*sn*(s[0]-s[1]);
}
double update(int count,const double *strain,const double *damage,const double *old,
              double *state,double *C,double Y0,double by,double Tf){
    double err=0., gate=Y0*Y0/(2.*E*.79);
    for(int j=0;j<count;j++){
        const double *e=strain+3*(j/3), *o=old+15*j;
        double *v=state+15*j, *K=C+9*(j/3);
        double x=e[0]-o[0], y=e[1]-o[1], xy=e[2]-2.*o[3];
        double rad=hypot(x-y,xy), c=rad>0.?(x-y)/rad:1., sn=rad>0.?xy/rad:0.;
        double t[3]={.5*(x+y+rad),.5*(x+y-rad),-o[2]};
        double tr=t[0]+t[1]+t[2], d=damage[j], g=1.e-6+.999999*(1.-d)*(1.-d);
        double bulk=L*(tr>=0.?g:1.);
        Point b;
        double dg=0.,f=local(&b,t,g,o[4],Y0,by,dg);
        if(!isfinite(f)) return -1.;
        int plastic=f>1.e-12*Y0;
        if(plastic){
            for(int it=0;it<25 && fabs(f)>1.e-12*Y0;it++){
                double step=-f/b.fp; int ok=0;
                for(int l=0;l<25;l++,step*=.5){
                    if(dg+step<0.) continue;
                    Point test;
                    double val=local(&test,t,g,o[4],Y0,by,dg+step);
                    if(isfinite(val)&&fabs(val)<fabs(f)){
                        b=test; dg+=step; f=val; ok=1; break;
                    }
                }
                if(!ok) return -2.;
            }
        }
        double mismatch=plastic?fabs(f):fmax(f,0.);
        err=fmax(err,mismatch/Y0);
        if(!(err<1.e-9)) return -3.;
        double dep[3],sig[3],psi=tr>0.?.5*L*tr*tr:0.;
        I3 {
            dep[i]=b.r*b.z[i]; sig[i]=bulk*tr+b.m+b.z[i];
            double ei=t[i]-dep[i];
            if(ei>0.) psi+=.5*M*ei*ei;
            err=fmax(err,fabs(sig[i]-bulk*tr-M*(ei>=0.?g:1.)*ei)/Y0);
            if(plastic) err=fmax(err,fabs(dep[i]-1.5*dg*b.z[i]/b.q)*E/Y0);
        }
        rotate(v,dep,c,sn);
        for(int i=0;i<4;i++) v[i]+=o[i];
        v[4]=o[4]+dg; v[5]=o[5]+b.Y*dg;
        double U=psi+.15*v[5];
        v[6]=fmax(o[6],U); v[7]=g*U;
        v[8]=o[8]+(Tf>0.?fmax(0.,v[7]-fmax(gate,o[7]))/Tf:0.);
        rotate(v+9,sig,c,sn); v[13]=psi; v[14]=b.Y;
        /* P maps in-plane engineering strain increments into the principal frame.
           The third row is engineering shear. Back transform is P transpose. */
        double P[3][3]={{.5*(1.+c),.5*(1.-c),.5*sn},
                        {.5*(1.-c),.5*(1.+c),-.5*sn},{-sn,sn,c}};
        double shear=(b.a[0]==b.a[1])?.5*b.a[0]*b.w[0]:.5*(b.z[0]-b.z[1])/rad;
        double den=b.w[0]+b.w[1]+b.w[2];
        for(int l=0;l<3;l++){
            double dm=(b.a[0]*b.w[0]*P[0][l]+b.a[1]*b.w[1]*P[1][l])/den;
            double dz[3],dr=0.;
            I3 {
                dz[i]=b.w[i]*(b.a[i]*(i<2?P[i][l]:0.)-dm);
                if(plastic) dr-=b.dr*1.5*b.z[i]*dz[i]/(b.q*b.fp);
            }
            double ds[2];
            for(int i=0;i<2;i++)
                ds[i]=bulk*(l<2)+dm+dz[i]+(b.dm+b.zm[i])*dr;
            I3 K[3*i+l]+=(P[0][i]*ds[0]+P[1][i]*ds[1]+P[2][i]*shear*P[2][l])/3.;
        }
    }
    return err;
}
