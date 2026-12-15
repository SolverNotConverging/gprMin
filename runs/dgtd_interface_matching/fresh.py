"""Apply the frozen exploratory design to an independent set. Never refit here."""
from assess import *

root=ROOT/'independent'
m=json.loads((root/'manifest.json').read_text())
assert m['status']=='complete' and set(m['completed'])==set(m['jobs']) and len(m['jobs'])==88
assert all(sha(REPO/f)==h for f,h in m['sources'].items())
assert all(sha(root/(f+'.npz'))==h for f,h in m['completed'].items())
s=AzimuthSet(root)
opts=library()
assert m['model']==opts['smaller_diagonal']
# Run the pre-specified, simple diagonal candidate and controls.
o={k:opts[k] for k in ['Whitney','Clock only','Axis only','current_diagonal','smaller_diagonal']}
df=run(s,'independent',o)
df['N']=np.tile(s.N.repeat(2),len(o))
assert df.fit_sample.eq(False).all() and df.shape[0]==176*len(o)
assert np.all(np.hypot(df.ky,df.kz)<2*np.pi/df.N)
df.to_csv(ROOT/'fresh_reflection.csv',index=False)
st=stats(df,[('fresh',df),('normal sweep',df[df.theta==0]),
             ('oblique',df[(df.theta>0)&(df.N>6)]),('near diagonal',df[df.N==6])])
st.to_csv(ROOT/'fresh_summary.csv',index=False)
print(st.query('group=="fresh" or model=="smaller_diagonal"')[['group','model','count','improved_total','min_total_gain','median_total_gain','principal_better','worst_P0_change_pp','max_sideband','phase']].round(5).to_string(index=False))
a=df[df.model=='smaller_diagonal']
for col in ['gain_total_dB','P0_gain_pp']:
    print(a.nsmallest(6,col)[['N','theta','phi','pol','total_dB','gain_total_dB','P0_gain_pp','P_other']].round(5).to_string(index=False))
print('balance',a.balance_error.abs().max())
