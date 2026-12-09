"""Exercise actual bash orchestration with a recording Python-command stand-in.
These tests verify launch arguments and failure handling, not neural execution.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(shutil.which('bash'),'Bash required')
class LaunchTests(unittest.TestCase):
    def run_script(self,fail=False,resume=False):
        script=Path(__file__).resolve().parents[1]/'scripts/train_and_evaluate.sh'
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/'data').mkdir();(root/'data/metadata.json').write_text('{}')
            fake=root/'record_python'
            fake.write_text(f'#!{sys.executable}\n'+
                'import os,sys,json\n'
                'with open(os.environ["CALL_LOG"],"a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")\n'
                'if sys.argv[1:3]==["-m","brickbybrick.voxel.train"] and os.environ.get("FAIL_TRAIN")=="1": sys.exit(7)\n')
            fake.chmod(0o755)
            env=os.environ.copy()
            for k in ('RESUME','RUN_DIR','EVAL_DIR','VALIDATE_DATA','LOG_CHECKPOINT'):
                env.pop(k,None)
            env.update(PYTHON_BIN=str(fake),CALL_LOG=str(root/'calls'),DATA_DIR=str(root/'data'),
                RUN_NAME='unit',DEVICE='cuda',WANDB_MODE='disabled',
                OCCUPANCY_WEIGHT='0.25',TYPE_WEIGHT='2',ANCHOR_WEIGHT='3',
                FAIL_TRAIN='1' if fail else '0')
            if resume:env['RESUME']=str(root/'saved/last.pt')
            else:env['RUN_DIR']=str(root/'run')
            r=subprocess.run(['bash',str(script)],cwd=root,env=env,capture_output=True,text=True)
            calls=[json.loads(s) for s in (root/'calls').read_text().splitlines()]
            return r,calls,str(root)

    def test_weights_paths_and_train_then_eval(self):
        r,calls,root=self.run_script()
        self.assertEqual(r.returncode,0,r.stderr)
        commands=[c for c in calls if c[0]=='-m']
        self.assertEqual([c[1] for c in commands],['brickbybrick.voxel.train','brickbybrick.voxel.evaluate'])
        train,evaluate=commands
        for flag,value in [('--occupancy-weight','0.25'),('--type-weight','2'),
                           ('--anchor-weight','3'),('--data',root+'/data')]:
            self.assertEqual(train[train.index(flag)+1],value)
        self.assertEqual(evaluate[evaluate.index('--checkpoint')+1],root+'/run/best.pt')
        self.assertEqual(evaluate[evaluate.index('--split')+1],'test')

    def test_failure_prevents_evaluation(self):
        r,calls,_=self.run_script(fail=True)
        self.assertEqual(r.returncode,7)
        self.assertFalse(any(c[:2]==['-m','brickbybrick.voxel.evaluate'] for c in calls))

    def test_resume_infers_checkpoint_directory(self):
        r,calls,root=self.run_script(resume=True)
        self.assertEqual(r.returncode,0,r.stderr)
        train=next(c for c in calls if c[:2]==['-m','brickbybrick.voxel.train'])
        self.assertEqual(train[train.index('--resume')+1],root+'/saved/last.pt')
        self.assertEqual(train[train.index('--run-dir')+1],root+'/saved')


if __name__=='__main__':unittest.main()
