function LOOCV_AdaptiveEMS
% MATLAB R2018a + Statistics and Machine Learning Toolbox.
% Full-cycle classification: offline validation, not causal online validation.
clearvars; clc; rng(42);
file='DC_Parameters_ImprovedClustering(2).xlsx';
if ~exist(file,'file'), file='DC_Parameters_ImprovedClustering.xlsx'; end
T=readtable(file,'Sheet','Cluster_Assignments');
names=cellstr(string(T{:,2})); X=T{:,3:7}; n=size(X,1);
assert(n==15 && all(isfinite(X(:))),'Expected 15 complete feature rows');
P=struct('m',1400,'Cr',0.012,'rho',1.225,'CdA',0.65,'g',9.81, ...
 'EbWh',6000,'SOC0',0.6,'SOCmin',0.2,'SOCmax',0.9,'Pbmax',60000, ...
 'etach',0.95,'etadis',0.95,'Pfmax',15000,'Pfopt',10000, ...
 'etamax',0.55,'keta',1e-9,'Paux',500,'regen',0.6,'LHV',120e6);
% Explicit units: change individual entries if source files use km/h.
units=repmat({'m/s'},n,1);
% Bwn driving cycle speed unit
units(strcmpi(names,'Bwn'))={'km/h'};
D=cell(n,1); missing={};
for i=1:n
 try
  [t,v]=readCycle(names{i});
  if strcmp(units{i},'km/h'), v=v/3.6; end
  assert(all(isfinite(t(:))) && all(isfinite(v(:))) && all(v(:)>=0),'Invalid trace');
  assert(abs(max(v(:))-X(i,2))<max(1,0.1*X(i,2)),'Peak speed differs from feature workbook; check units/trace');
  D{i}=makeDemand(t,v,P);
 catch ME
  missing{end+1}=sprintf('%s: %s',names{i},ME.message); %#ok<AGROW>
 end
end
assert(isempty(missing),'Cycle data missing/invalid:\n%s',strjoin(missing,sprintf('\n')));
base=zeros(n,3); for i=1:n, base(i,:)=simulate(D{i},P,60000,.6); end
out='LOOCV_Results.xlsx'; if exist(out,'file'), delete(out); end
% Recompute in-sample reference using identical corrected feature pipeline.
[ids,~]=fitClusters(X,X); ins=zeros(n,5); allWeights=[];
for c=1:3
 ix=find(ids==c); [r,t,j]=fitWeights(D(ix),base(ix,:),P);
 allWeights=[allWeights;0,c,numel(ix),r,5*r,5,t,j]; %#ok<AGROW>
 for i=ix(:)', ins(i,:)=metrics(D{i},P,r,t); end
end
cv=zeros(n,5); fixed=cv; original=cv; assigned=zeros(n,1); selected=zeros(n,2);
for i=1:n
 tr=find((1:n)'~=i); [lab,testLab]=fitClusters(X(tr,:),X(i,:)); assigned(i)=testLab;
 for c=1:3
  ix=tr(lab==c); [r,t,j]=fitWeights(D(ix),base(ix,:),P);
  allWeights=[allWeights;i,c,numel(ix),r,5*r,5,t,j]; %#ok<AGROW>
  if c==testLab, selected(i,:)=[r,t]; end
 end
 cv(i,:)=metrics(D{i},P,selected(i,1),selected(i,2));
 [r,t,j]=fitWeights(D(tr),base(tr,:),P);
 allWeights=[allWeights;i,0,numel(tr),r,5*r,5,t,j]; %#ok<AGROW>
 fixed(i,:)=metrics(D{i},P,r,t); original(i,:)=metrics(D{i},P,60000,.6);
 fprintf('Fold %d/%d %s: H2 %.4f g, RMS %.6f, final SOC %.6f\n',i,n,names{i},cv(i,1),cv(i,2),cv(i,3));
end
W=array2table(allWeights,'VariableNames',{'Fold','Cluster','TrainingCount','Ratio','w_H2','w_SOC','Target','Objective'});
writetable(W,out,'Sheet','Weights');
A=table(names,ids,assigned,selected(:,1),selected(:,2),'VariableNames',{'Cycle','InSampleCluster','FoldCluster','Ratio','Target'});
labels={'H2_g','SOC_RMS','FinalSOC','Unmet_kWh','H2_g_km'}; blocks={ins,cv,fixed,original}; prefixes={'InSample','LOOCV','FixedOptimized','OriginalBaseline'};
for b=1:4
 for k=1:5, A.([prefixes{b} '_' labels{k}])=blocks{b}(:,k); end
end
writetable(A,out,'Sheet','PerCycle');
M=zeros(4,6); for b=1:4, q=blocks{b}; M(b,:)=[sum(q(:,1)),mean(q,1)]; end
S=array2table(M,'VariableNames',{'TotalH2_g','MeanH2_g','MeanSOC_RMS','MeanFinalSOC','MeanUnmet_kWh','MeanH2_g_km'}); S.Method=prefixes';
writetable(S,out,'Sheet','Summary'); disp(S);
fprintf('LOOCV change: H2 %.4f%%, SOC RMS %.4f%%\n',100*(M(2,2)/M(1,2)-1),100*(M(2,3)/M(1,3)-1));
if any(A.LOOCV_Unmet_kWh>1e-6) || any(A.FixedOptimized_Unmet_kWh>1e-6), warning('Unmet demand: inspect feasibility before interpreting fuel savings'); end
end
function [lab,testLab]=fitClusters(X,Y)
keep=std(X,0,1)>0; X=X(:,keep); Y=Y(:,keep);
for j=1:size(X,2)
 if all(X(:,j)>=0) && skewness(X(:,j))>1
  assert(all(Y(:,j)>=0),'Negative test feature for log transform'); X(:,j)=log1p(X(:,j)); Y(:,j)=log1p(Y(:,j));
 end
end
R=corr(X); drop=false(1,size(X,2));
for i=1:size(X,2)-1, for j=i+1:size(X,2), if abs(R(i,j))>=.95, drop(j)=true; end; end; end
X=X(:,~drop); Y=Y(:,~drop); m=median(X,1); s=iqr(X,1); s(s==0)=1;
X=(X-m)./s; Y=(Y-m)./s;
[C,Z,~,~,e,mu]=pca(X,'Centered',true); k=find(cumsum(e)>=95,1); assert(~isempty(k));
Z=Z(:,1:k); Y=(Y-mu)*C(:,1:k); lab=cluster(linkage(Z,'ward'),'maxclust',3);
assert(numel(unique(lab))==3,'Expected three training clusters');
dist=zeros(size(Y,1),3); for c=1:3, dist(:,c)=sum((Y-mean(Z(lab==c,:),1)).^2,2); end
[~,testLab]=min(dist,[],2);
end
function [r,t,j]=fitWeights(D,base,P)
s=max(mean(base,1),[1e-6 1e-4 1e-4]); rb=[1e3 1e6]; tb=[.5 .7];
f=@(z)clusterObjective(z,D,P,s(1),s(2),s(3),.5,.5,.25,rb,tb);
starts=[log10(60000),.6;4,.55;5,.65;3.5,.6;5.5,.55]; j=Inf;
for a=1:size(starts,1)
 [z,~]=fminsearch(f,starts(a,:),optimset('Display','off','MaxFunEvals',450,'MaxIter',250,'TolX',1e-5));
 z=[min(max(z(1),3),6),min(max(z(2),.5),.7)]; val=f(z);
 if val<j, j=val; r=10^z(1); t=z(2); end
end
end
function q=metrics(D,P,r,t)
R=simulateDetailed(D,P,'AB',r,t,struct(),struct()); q=[R.H2_g,R.SOC_RMS,R.SOC_end,R.Unmet_kWh,R.H2_g_km];
end

function J=clusterObjective(z,D,P,sH,sS,sT,lamH,lamS,lamT,rB,tB)
 % Hard limits plus smooth penalty prevent unconstrained search drift.
 zz=[min(max(z(1),log10(rB(1))),log10(rB(2))), ...
     min(max(z(2),tB(1)),tB(2))];
 penalty=100*sum((z-zz).^2);
 r=10^zz(1); tar=zz(2); M=zeros(numel(D),3);
 for k=1:numel(D),M(k,:)=simulate(D{k},P,r,tar);end
 J=lamH*mean(M(:,1))/max(sH,eps)+ ...
   lamS*mean(M(:,2))/max(sS,eps)+ ...
   lamT*mean(M(:,3))/max(sT,eps)+penalty;
end
function result=simulate(D,P,ratio,target)
 % Use identical physical transition for calibration and comparison.
 R=simulateDetailed(D,P,'AB',ratio,target,struct(),struct());
 result=[R.H2_g_km,R.SOC_RMS,R.TerminalSOC_Error];
end
function D=makeDemand(t,v,P)
 t=t(:);v=v(:);assert(numel(t)>2 && numel(t)==numel(v));
 assert(all(diff(t)>0),'Time must increase strictly');
 % Speed already converted explicitly by caller.
 a=[0;diff(v)./diff(t)];
 traction=(P.m*a+P.m*P.g*P.Cr+0.5*P.rho*P.CdA*v.^2).*v;
 D.t=t;D.v=v;D.Pdem=max(traction,0)+P.Paux;
 D.Pregen=min(traction,0)*P.regen;
end
function [t,v]=readCycle(name)
 if exist([name '.mat'],'file')
  S=load([name '.mat']);fn=fieldnames(S);
  for k=1:numel(fn)
   x=S.(fn{k});
   if isa(x,'timeseries'),t=x.Time;v=x.Data;return;end
  end
  for k=1:numel(fn)
   x=S.(fn{k});
   if isnumeric(x)&&ismatrix(x)&&size(x,2)>=2&&size(x,1)>2
    t=x(:,1);v=x(:,2);return;
   end
  end
  if isfield(S,'time')&&isfield(S,'speed'),t=S.time;v=S.speed;return;end
  if isfield(S,'t')&&isfield(S,'v'),t=S.t;v=S.v;return;end
  error('Cannot find time/speed in %s.mat',name);
 elseif exist([name '.csv'],'file')
  x=csvread([name '.csv']);t=x(:,1);v=x(:,2);
 else,error('Missing cycle %s',name);
 end
end

%% ================= BENCHMARK IMPLEMENTATION =================
function R=simulateDetailed(D,P,mode,ratio,target,DP,ECMS)
% Battery sign convention: Pb>0 discharges; Pb<0 charges.
% Unmet power is reported rather than silently ignored.
N=numel(D.t); soc=P.SOC0; h2=0; ss=0; unmet=0;curtailed=0;
if strcmp(mode,'DP')
 grid=linspace(P.SOCmin,P.SOCmax,DP.nSOC)';
 V=zeros(DP.nSOC,N); V(:,N)=DP.terminalPenalty*(grid-P.SOC0).^2;
 actions=linspace(0,P.Pfmax,DP.nFC);
 for k=N-1:-1:1
  dt=D.t(k+1)-D.t(k); Jcur=inf(size(grid));
  for pf=actions
   [sn,dh,short,spill]=stepPower(grid,pf,D.Pdem(k),D.Pregen(k),dt,P);
   val=dh+DP.socRunningPenalty*dt*(sn-P.SOC0).^2+ ...
       interp1(grid,V(:,k+1),sn,'linear');
   % Common explicit unmet-demand penalty, not a hidden max-power fallback.
   val=val+1e3*short*dt/3.6e6;
   Jcur=min(Jcur,val);
  end
  V(:,k)=Jcur;
 end
end
for k=1:N-1
 dt=D.t(k+1)-D.t(k); demand=D.Pdem(k); regen=D.Pregen(k);
 if strcmp(mode,'AB')
  if soc>target,shareA=0.2;
  elseif soc<0.35,shareA=0.9;
  else,shareA=0.9-0.7*(soc-0.35)/(target-0.35);end
  shares=[shareA,min(max(0.6+2*(target-soc),0),1)];
  pfOptions=min(P.Pfmax,shares*demand);
 elseif strcmp(mode,'DP')
  pfOptions=actions; % re-optimize at actual continuous SOC using cost-to-go
 else
  pfOptions=linspace(0,P.Pfmax,ECMS.nFC);
 end
 best=Inf;chosen=[soc,0,0,0];
 for a=1:numel(pfOptions)
  pf=pfOptions(a);
  [sn,dh,short,spill,pb]=stepPower(soc,pf,demand,regen,dt,P);
  if strcmp(mode,'AB')
   cost=ratio*dh+(target-sn)^2;
  elseif strcmp(mode,'DP')
   cost=dh+DP.socRunningPenalty*dt*(sn-P.SOC0)^2+ ...
       interp1(grid,V(:,k+1),sn,'linear');
  else
   % Equivalent H2 mass for net battery energy depletion, with SOC feedback.
   % Positive battery discharge incurs an equivalent-fuel penalty.
   factor=max(0.1,ECMS.nominal+ECMS.feedbackGain*(P.SOC0-soc));
   cost=dh+factor*ECMS.eqH2perJ*pb*dt;
  end
  % Common feasibility penalty prevents 'free' energy from unmet demand.
  cost=cost+1e3*short*dt/3.6e6;
  if cost<best,best=cost;chosen=[sn,dh,short,spill];end
 end
 soc=chosen(1);h2=h2+chosen(2);unmet=unmet+chosen(3)*dt/3.6e6;
 curtailed=curtailed+chosen(4)*dt/3.6e6;
 ss=ss+(soc-P.SOC0)^2;
end
km=trapz(D.t,D.v)/1000;
R=struct('H2_g',h2*1000,'H2_g_km',h2*1000/max(km,1e-3),...
 'SOC_RMS',sqrt(ss/(N-1)),'SOC_end',soc,...
 'TerminalSOC_Error',abs(soc-P.SOC0),...
 'Unmet_kWh',unmet,'Curtailed_kWh',curtailed);
end
function [socNext,h2,short,spill,pb]=stepPower(soc,pf,demand,regen,dt,P)
% Reconcile battery power, SOC bounds, and power limits.
% Note: surplus FC energy is curtailed (not assumed exported).
net=demand-pf+regen;
pb=min(max(net,-P.Pbmax),P.Pbmax);
% Limit discharge and charging to SOC physical boundaries.
maxDis=max(0,(soc-P.SOCmin)*P.EbWh*3600*P.etadis/dt);
maxCh=max(0,(P.SOCmax-soc)*P.EbWh*3600/(P.etach*dt));
pb=min(max(pb,-maxCh),maxDis);
short=max(0,net-pb);spill=max(0,pb-net);
dE=-max(pb,0)*dt/(3600*P.etadis)-min(pb,0)*dt*P.etach/3600;
socNext=min(max(soc+dE/P.EbWh,P.SOCmin),P.SOCmax);
eff=max(0.05,P.etamax-P.keta*(pf-P.Pfopt)^2);
h2=pf*dt/(eff*P.LHV);
end


