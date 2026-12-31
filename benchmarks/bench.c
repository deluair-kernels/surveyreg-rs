// Same sorted SoA columns, eight reduction lanes, PSU moments and Taylor sweep as Rust.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

int main(void) {
    FILE *in = fopen("nhanes.csv", "r");
    char line[512];
    if (!in || !fgets(line, sizeof line, in)) return 1;
    size_t n = 0;
    while (fgets(line, sizeof line, in)) n++;
    rewind(in);
    if (!n || !fgets(line, sizeof line, in)) return 1;
    double *w = malloc(n*sizeof *w), *x = malloc(n*sizeof *x), *y = malloc(n*sizeof *y);
    size_t *ends = calloc(n+1,sizeof *ends), *strata = calloc(n+1,sizeof *strata);
    if (!w || !x || !y || !ends || !strata) return 1;
    int h=0,p=0;
    size_t groups=0, count=0;
    for (size_t i=0; i<n; ++i) {
        if (!fgets(line,sizeof line,in)) return 1;
        char *ptr=line;
        int a=strtol(ptr,&ptr,10);
        if (*ptr++!=',') return 1;
        int b=strtol(ptr,&ptr,10);
        if (*ptr++!=',') return 1;
        w[i]=strtod(ptr,&ptr);
        if (*ptr++!=',') return 1;
        x[i]=strtod(ptr,&ptr);
        if (*ptr++!=',') return 1;
        y[i]=strtod(ptr,&ptr);
        if (*ptr!=',' || !isfinite(w[i]) || w[i]<0 || !isfinite(x[i]) || !isfinite(y[i])) return 1;
        if (i && (a<h || (a==h && b<p))) return 1;
        if (i && (a!=h || b!=p)) ends[++groups]=i;
        if (i && a!=h) strata[++count]=groups;
        h=a; p=b;
    }
    ends[++groups]=n;
    strata[++count]=groups;
    double (*s)[5]=calloc(groups,sizeof *s);
    if (!s) return 1;
    for (size_t i=0;i<count;i++) if(strata[i+1]-strata[i]<2) return 1;
    double start=now(), origin=x[0], total[5]={0};
    for (size_t g=0; g<groups; ++g) {
        double lanes[5][8]={{0}};
        size_t i=ends[g],end=ends[g+1];
        for (; i+8<=end; i+=8) {
            for (int j=0;j<8;j++) {
                double t=x[i+j]-origin, wx=w[i+j]*t;
                lanes[0][j]+=w[i+j];
                lanes[1][j]+=wx;
                lanes[2][j]=fma(w[i+j],y[i+j],lanes[2][j]);
                lanes[3][j]=fma(wx,t,lanes[3][j]);
                lanes[4][j]=fma(wx,y[i+j],lanes[4][j]);
            }
        }
        for(int j=0;j<5;j++) for(int k=0;k<8;k++) s[g][j]+=lanes[j][k];
        for (; i<end; i++) {
            double t=x[i]-origin,wx=w[i]*t;
            s[g][0]+=w[i]; s[g][1]+=wx; s[g][2]+=w[i]*y[i];
            s[g][3]+=wx*t; s[g][4]+=wx*y[i];
        }
        for(int j=0;j<5;j++) total[j]+=s[g][j];
    }
    double sw=total[0], mu=total[1]/sw, ss=total[3]-mu*total[1];
    if(!isfinite(ss)||ss<=sqrt(0x1p-52)*total[3]) return 1;
    double b=(total[4]-mu*total[2])/ss, a=total[2]/sw-b*mu;
    double v0=0,c=0,v1=0;
    for(size_t j=0;j<count;j++) {
        double m0=0,m1=0,nh=strata[j+1]-strata[j];
        for(size_t g=strata[j];g<strata[j+1];g++) {
            double u=s[g][2]-a*s[g][0]-b*s[g][1];
            double v=(s[g][4]-a*s[g][1]-b*s[g][3]-mu*u)/ss;
            double d0=u/sw-(origin+mu)*v-m0,d1=v-m1,k=g-strata[j]+1;
            m0+=d0/k; m1+=d1/k;
            double f=(k-1)/k*nh/(nh-1);
            v0+=f*d0*d0; c+=f*d0*d1; v1+=f*d1*d1;
        }
    }
    a-=b*origin;
    if(!isfinite(a+b+v0+v1+c))return 1;
    double ms=(now()-start)*1000;
    printf("%.17g %.17g %.17g %.17g %.17g %.17g %zu\n",ms,a,b,sqrt(v0),sqrt(v1),c,n);
    free(w);free(x);free(y);free(ends);free(strata);free(s);fclose(in);
}
