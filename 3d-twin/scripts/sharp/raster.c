// Front-to-back Gaussian splat rasteriser (pinhole). clang -O3 -ffast-math -shared -o raster.dylib raster.c
#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef struct {float z; int i;} ZI;
static int cmp(const void*a,const void*b){float d=((ZI*)a)->z-((ZI*)b)->z;return (d>0)-(d<0);}
// P n*3, Cv n*6 (xx,xy,xz,yy,yz,zz world cov), al n, col n*3, R 3x3 world->cam, t 3; outputs rgb HxWx3, dep HxW (median depth z), acc HxW
void render(int n,const float*P,const float*Cv,const float*al,const float*col,const float*R,const float*t,float f,int W,int H,int ya,int yb,float*rgb,float*dep,float*acc){
  ZI*z=malloc(sizeof(ZI)*n); int m=0; float cx=W*.5f,cy=H*.5f;
  for(int i=0;i<n;i++){const float*p=P+3*i;float Z=R[6]*p[0]+R[7]*p[1]+R[8]*p[2]+t[2];if(Z<.01f)continue;z[m].z=Z;z[m++].i=i;}
  qsort(z,m,sizeof(ZI),cmp);
  float*T=malloc(sizeof(float)*W*H);for(int i=0;i<W*H;i++)T[i]=1;int tw=(W+15)/16;int*live=malloc(sizeof(int)*tw*(H/16+1));for(int i=0;i<tw*(H/16+1);i++)live[i]=0;for(int y=ya;y<yb;y++)for(int x=0;x<W;x++)live[y/16*tw+x/16]++;long left=(long)W*(yb-ya);
  for(int k=0;k<m&&left>0;k++){int i=z[k].i;const float*p=P+3*i,*c=Cv+6*i;float Z=z[k].z;
    float X=R[0]*p[0]+R[1]*p[1]+R[2]*p[2]+t[0],Y=R[3]*p[0]+R[4]*p[1]+R[5]*p[2]+t[1],u=f*X/Z+cx,v=f*Y/Z+cy;
    if(fabsf(X)>1.6f*Z*(cx/f)||fabsf(Y)>1.6f*Z*(cy/f))continue;
    float a[3],b[3];for(int j=0;j<3;j++){a[j]=f/Z*(R[j]-X/Z*R[6+j]);b[j]=f/Z*(R[3+j]-Y/Z*R[6+j]);}
    #define Q(r,s) (r[0]*(c[0]*s[0]+c[1]*s[1]+c[2]*s[2])+r[1]*(c[1]*s[0]+c[3]*s[1]+c[4]*s[2])+r[2]*(c[2]*s[0]+c[4]*s[1]+c[5]*s[2]))
    float A=Q(a,a)+.1f,B=Q(a,b),D=Q(b,b)+.1f,det=A*D-B*B;if(det<=0)continue;
    float rx=3*sqrtf(A),ry=3*sqrtf(D);int x0=fmaxf(0,u-rx),x1=fminf(W-1,u+rx+1),y0=fmaxf(ya,v-ry),y1=fminf(yb-1,v+ry+1);if(x0>x1||y0>y1)continue;
    float ia=D/det,ib=-B/det,id=A/det,o=al[i];const float*q=col+3*i;
    for(int y=y0;y<=y1;y++){float dy=y+.5f-v,h=B*B-A*(dy*dy*0);(void)h;
      // horizontal extent of the 3-sigma ellipse on this row
      float r2=9-dy*dy/D;if(r2<=0)continue;float mid=u+B/D*dy,hw=sqrtf(r2/ia);int xa=fmaxf(x0,mid-hw-1),xb=fminf(x1,mid+hw+1);
      for(int x=xa;x<=xb;x++){if(!live[y/16*tw+x/16]){x|=15;continue;}int j=y*W+x;float Tj=T[j];if(Tj<.01f)continue;float dx=x+.5f-u,e=ia*dx*dx+2*ib*dx*dy+id*dy*dy;if(e>9)continue;
      float w=o*expf(-.5f*e),q0=Tj*w;rgb[3*j]+=q0*q[0];rgb[3*j+1]+=q0*q[1];rgb[3*j+2]+=q0*q[2];float Tn=Tj*(1-w);if(Tj>=.5f&&Tn<.5f)dep[j]=Z;T[j]=Tn;if(Tn<.01f){live[y/16*tw+x/16]--;left--;}}}
  }
  for(int j=ya*W;j<yb*W;j++)acc[j]=1-T[j];free(T);free(live);free(z);
}
