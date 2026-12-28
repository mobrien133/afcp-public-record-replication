#!/usr/bin/env python3
"""
afcp_26_tests.py -- AFCP paper: the allowance rule, exposure by year, time to resolution, size, technology, launch, and the Inspector General's estimate.
RULE (fixed 2026-12-26, before afcp_23 ran): the paper says the pilot changed allowances only if (1) the break at December 15, 2024 in allowances
without an RCE is larger than at 95 percent of other weeks AND (2) the art-unit exposure estimate is larger than in every earlier year.
Everything marked sensitivity, and everything on time to resolution, was not covered by a rule fixed beforehand.
RUN  python afcp_26_tests.py --data <metering_out>   Reads afcp_out/afcp23_*.csv.gz and afcp_episodes.csv. Writes afcp_out/afcp26_tests.txt.
     python afcp_26_tests.py                       Without application records: reruns all but the Inspector General rows (afcp_31 covers those), writes nothing,
                                                   and stops unless every line printed is in afcp26_tests.txt.
"""
import argparse, contextlib, io, os, sys
import numpy as np, pandas as pd
p = argparse.ArgumentParser(); p.add_argument("--data"); A = p.parse_args()
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "afcp_out") + os.sep

d=pd.read_csv(R+'afcp23_daily.csv.gz',parse_dates=['d']); ag=pd.read_csv(R+'afcp23_age.csv.gz'); m=pd.read_csv(R+'afcp23_month.csv.gz',dtype={'au':str}); m['au']=m.au.fillna('')
EV=['resp','req','rce','allowance']
def weekly(dd,aa,ev,ref=(2022.5,2024.0)):
    ix=pd.date_range('2010-01-01',d.d.max()); F=dd.groupby('d').finals.sum().reindex(ix,fill_value=0).values.astype(float)
    q=ix.year+(ix.quarter-1)/4; nf=F[(q>=ref[0])&(q<=ref[1])].sum()
    c=aa[(aa.q>=ref[0])&(aa.q<=ref[1])].groupby('age')[ev].sum().reindex(range(183),fill_value=0).values/nf
    w=pd.DataFrame({'day':ix,'rec':dd.groupby('d')[ev].sum().reindex(ix,fill_value=0).values,'exp':np.convolve(F,c)[:len(F)]})
    w['week']=w.day-pd.to_timedelta((w.day.dt.dayofweek+1)%7,unit='D'); return w.groupby('week')[['rec','exp']].sum()
def brk(G,t,k=5):
    t=pd.Timestamp(t);D=pd.Timedelta(weeks=k); x=G[(G.index>=t)&(G.index<t+D)].sum(); y=G[(G.index<t)&(G.index>=t-D)].sum(); return np.log(x.rec/x.exp)-np.log(y.rec/y.exp)

# self-test: a planted break of -0.30 in log(recorded / expected) must come back; gate: known number of utility final rejections
_w = pd.date_range("2024-06-02", periods=60, freq="7D"); _g = pd.DataFrame({"exp": 100.0, "rec": np.where(_w >= pd.Timestamp("2024-12-15"), 100 * np.exp(-.3), 100.0)}, index=_w)
if abs(brk(_g, "2024-12-15") + .3) > 1e-9 or abs(brk(_g, "2024-10-06")) > 1e-9: sys.exit("SELF-TEST FAIL")
if m.n.sum() != 3916527 or d[d.d >= "2010-01-01"].finals.sum() != 3916527: sys.exit("GATE FAIL %d %d" % (m.n.sum(), d.finals.sum()))
print("SELF-TEST PASS\nGATE PASS 3916527")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    print('last day',d.d.max())
    def table(dd,aa,k,start):
        for ev in EV:
            if ev=='req': continue
            G=weekly(dd,aa,ev); D=pd.Timedelta(weeks=k); lo,hi=pd.Timestamp('2024-12-15'),pd.Timestamp('2025-01-19')
            W=[t for t in G.index if t-D>=pd.Timestamp(start) and t+D<=pd.Timestamp('2026-05-31') and not (t-D<hi+D and t+D>lo-D+pd.Timedelta(0) and t+D>lo and t-D<hi+D)]
            p=np.array([brk(G,t,k) for t in W]); b=brk(G,lo,k); f=brk(G,hi,k)
            se=[float(round(brk(G,'%d-12-%02d'%(y,{2023:17,2022:18,2021:19,2020:20,2019:15,2018:16,2017:17,2016:18,2015:20,2014:21}[y]),k),3)) for y in range(2014,2024)]
            print('%-10s k=%d Dec15 %+.3f | Jan19 %+.3f | n %d, 2.5/5/95/97.5 pct %s | share as extreme (abs) %.3f | share below %.3f | same week 2014-2023 %s'%(ev,k,b,f,len(p),np.round(np.percentile(p,[2.5,5,95,97.5]),3),np.mean(abs(p)>=abs(b)),np.mean(p<=b),se))
    print('ALL, weeks from Oct 2022'); table(d,ag,5,'2022-10-02'); print('sensitivity: weeks from Oct 2014'); table(d,ag,5,'2014-10-05'); print('sensitivity: 10-week windows'); table(d,ag,10,'2014-10-05')
    for l in (0,1): print('earlier RCE',l); table(d[d.later==l],ag[ag.later==l],5,'2022-10-02')
    for s in (0,1): print('small',s); table(d[d.small==s],ag[ag.small==s],5,'2022-10-02')
    u=m[m.month.between('2022-07','2023-12')].groupby('au')[['n','req182']].sum(); u=u[u.n>=50]; u['use']=u.req182/u.n
    def ld(y,a,b,src=m,use=u.use):
        A=src[src.month.between(*a)].groupby('au')[['n',y]].sum(); B=src[src.month.between(*b)].groupby('au')[['n',y]].sum(); z=A.join(B,lsuffix='a',rsuffix='b',how='inner').join(use.rename('use'),how='inner'); z=z[(z.na>=20)&(z.nb>=20)]
        dd=z[y+'b']/z.nb-z[y+'a']/z.na; w=z.na*z.nb/(z.na+z.nb); X=np.c_[np.ones(len(z)),z.use]; W=w.values[:,None]; Ai=np.linalg.inv(X.T@(X*W)); be=Ai@(X.T@(dd*w)); e=(dd-X@be).values; S=X*(w.values*e)[:,None]; s=np.sqrt(np.diag(Ai@(S.T@S)@Ai)); return be[1],s[1],len(z)
    Y=['resp182','rce365','all365','aba365','anyall182','anyall365','resolved182','resolved365','days365']
    print('\nEXPOSURE Jan-May against Jan-May a year earlier')
    print(pd.DataFrame({y:{t:'%+.3f (%.3f)'%ld(y,('%d-01'%(t-1),'%d-05'%(t-1)),('%d-01'%t,'%d-05'%t))[:2] for t in range(2025,2014,-1)} for y in Y}).to_string())


    V=['resp182','req182','rce365','all365','aba365','anyall182','anyall365','resolved182','resolved365','days365']
    sh=lambda x:(x[V].sum()/x.n.sum())
    P={'2012 Jan-May':('2012-01','2012-05'),'2014 Jan-May':('2014-01','2014-05'),'2023 Jan-May':('2023-01','2023-05'),'2024 Jan-May':('2024-01','2024-05'),'2025 Jan-May':('2025-01','2025-05')}
    f=lambda s:pd.DataFrame({k:sh(s[s.month.between(*v)]) for k,v in P.items()}).round(4)
    print('ALL');print(f(m).to_string())
    for nm,c in (('large',m.small==0),('small or micro',m.small==1)): print(nm);print(f(m[c]).loc[['resp182','req182','rce365','all365','anyall365','resolved365','days365']].to_string())
    m['tc']=m.au.str[:2]
    r=[]
    for tc,s in m.groupby('tc'):
        a=sh(s[s.month.between('2024-01','2024-05')]);b=sh(s[s.month.between('2025-01','2025-05')]);n=s[s.month.between('2025-01','2025-05')].n.sum()
        if n>1500: r.append((tc,n,sh(s[s.month.between('2022-07','2023-12')]).req182,b.resp182-a.resp182,b.rce365-a.rce365,b.all365-a.all365,b.resolved365-a.resolved365))
    print(pd.DataFrame(r,columns=['centre','finals 2025','use','d resp','d rce','d allow','d resolved']).round(3).to_string())
    # standard errors for aggregate change, clustered by art unit
    def agg(y,a,b):
        A=m[m.month.between(*a)].groupby('au')[['n',y]].sum();B=m[m.month.between(*b)].groupby('au')[['n',y]].sum()
        pa,pb=A[y].sum()/A.n.sum(),B[y].sum()/B.n.sum(); i=A.index.union(B.index);A=A.reindex(i,fill_value=0);B=B.reindex(i,fill_value=0)
        e=(B[y]-pb*B.n)/B.n.sum()-(A[y]-pa*A.n)/A.n.sum(); return pb-pa,np.sqrt((e**2).sum())
    print('\nchange Jan-May on Jan-May, all art units (se by art unit)')
    print(pd.DataFrame({y:{t:'%+.3f (%.3f)'%agg(y,('%d-01'%(t-1),'%d-05'%(t-1)),('%d-01'%t,'%d-05'%t)) for t in range(2025,2010,-1)} for y in ['resp182','rce365','all365','anyall365','resolved182','resolved365','days365']}).to_string())
    # launch exposure
    lu=m[m.month.between('2013-10','2014-09')].groupby('au')[['n','req182']].sum();lu=lu[lu.n>=50];lu['use']=lu.req182/lu.n
    print('\nLAUNCH exposure: use Oct 2013-Sep 2014, mean %.3f'%(lu.req182.sum()/lu.n.sum()))
    for a,b in (((2012),(2014)),((2010),(2012)),((2011),(2012))): print(b,'on',a,{y:'%+.3f (%.3f)'%ld(y,('%d-01'%a,'%d-05'%a),('%d-01'%b,'%d-05'%b),use=lu.use)[:2] for y in ['resp182','rce365','all365','anyall365','resolved365']})
    # Inspector General: requests May-Nov 2013
    if A.data:
        E=pd.read_csv(os.path.join(A.data,'afcp_episodes.csv'),usecols=['art_unit','foa_date','episode_type','path','days_foa_foar','days_to_terminal'],low_memory=False)
        E['f']=pd.to_datetime(E.foa_date,errors='coerce');E['r']=E.f+pd.to_timedelta(E.days_foa_foar,unit='D');E['e']=E.f+pd.to_timedelta(E.days_to_terminal,unit='D')
        print('\nterminal before response share',(E.days_to_terminal<E.days_foa_foar).mean(),E.days_to_terminal.isna().mean())
        q=E[(E.episode_type=='afcp')&(E.r>='2013-05-19')&(E.r<='2013-11-30')]; print('requests May 19-Nov 30, 2013:',len(q),'(Inspector General 16,598)')
        for c in ('2013-09-30','2013-11-30','2014-01-31','2014-06-30','2026-06-14'):
            k=q.e<=c; print(c,'RCE so far %.3f, ended so far %.3f, RCE among ended %.3f'%(((q.path=='rce')&k).mean(),k.mean(),(q.path[k]=='rce').mean()))
        o=E[(E.episode_type!='afcp')&(E.r>='2013-05-19')&(E.r<='2013-11-30')]; print('responses with no request, RCE in the end %.3f, n %d'%((o.path=='rce').mean(),len(o)))
    z=m[m.month.between('2013-02','2013-10')]; print('all finals Feb-Oct 2013, RCE within 365: %.3f'%(z.rce365.sum()/z.n.sum()))
print(buf.getvalue())
if A.data: open(R + "afcp26_tests.txt", "w").write(buf.getvalue()); print("FINISHED"); sys.exit()
old = set(open(R + "afcp26_tests.txt").read().split("\n")); new = [l for l in buf.getvalue().split("\n") if l.strip()]; miss = [l for l in new if l not in old]
if miss: sys.exit("NOT REPRODUCED, %d of %d lines, first: %s" % (len(miss), len(new), miss[0]))
print("REPRODUCED: all %d lines are in the saved file" % len(new))
