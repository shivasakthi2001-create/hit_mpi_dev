import glob,struct,json
from pathlib import Path

def read(prefix):
 result={}
 for name in glob.glob(prefix+'.rank*.bin'):
  data=Path(name).read_bytes();assert len(data)%32==0
  for row in struct.iter_unpack('<Qffffff',data):
   assert row[0] not in result
   result[row[0]]=row[1:]
 assert len(result)==58,len(result)
 return result
def raw(prefix):
 result={}
 for name in glob.glob(prefix+'.rank*.bin'):
  data=Path(name).read_bytes()
  for offset in range(0,len(data),32):
   index=struct.unpack_from('<Q',data,offset)[0]
   assert index not in result
   result[index]=data[offset+8:offset+32]
 return result
reference_raw=raw('n32-r1')
for ranks in [2,4]:assert raw('n32-r'+str(ranks))==reference_raw,'CUDA force differs bitwise by partition'
reference=read('n32-r1')
for ranks in [2,4]:assert read('n32-r'+str(ranks))==reference,'partition-dependent CUDA force'
for n,prefix in [(32,'n32-r1'),(512,'n512-r2')]:
 values=read(prefix);nz=n//2+1
 for index,a in values.items():
  z=index%nz;y=(index//nz)%n;x=index//(n*nz)
  if z==0:
   b=values[((n-x)%n*n+(n-y)%n)*nz]
   for c in range(3):assert a[2*c]==b[2*c] and a[2*c+1]==-b[2*c+1]
Path('standalone-validation.json').write_text(json.dumps({'cpu32':True,'cuda32_ranks':[1,2,4],'cuda512_ranks':[2],'cuda_partition_exact':True,'hermitian_pairs_exact':True,'scope':'Standalone force generator, not RK3/solver integration or ground-truth validation'},indent=2)+'\n')
print('STANDALONE_GENERATOR_TESTS_PASSED')
