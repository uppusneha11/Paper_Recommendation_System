"""
launch_embed.py
---------------
Phase 3: Generate BERT (sentence-transformers) embeddings and build the FAISS index for semantic search.

Launches a GPU EC2 instance on the Deep Learning AMI (which ships with NVIDIA drivers and a CUDA-enabled PyTorch environment at /opt/pytorch), activates that environment, installs the extra packages we need, uploads embed_script.py, and starts it.
"""

import boto3
import paramiko
import time
import os
import sys

KEY_PATH      = '/Users/snehauppu/Downloads/openalex-keypair.pem'
KEY_NAME      = 'openalex-keypair'
IAM_ROLE      = 'openalex-transfer-role'
REGION        = 'us-east-1'
INSTANCE_TYPE = 'g4dn.2xlarge'
AMI_ID        = 'ami-0f147be39bd3dd0c3'
BUCKET        = 'academic-paper-recommendation-system'
EMBED_SCRIPT  = 'embed_script.py'

ACTIVATE      = 'source /opt/pytorch/bin/activate'


def wait_for_instance(ec2_client, instance_id):
    print(f'  Waiting for {instance_id}...')
    waiter = ec2_client.get_waiter('instance_running')
    waiter.wait(InstanceIds=[instance_id])
    response = ec2_client.describe_instances(InstanceIds=[instance_id])
    ip = response['Reservations'][0]['Instances'][0].get('PublicIpAddress')
    print(f'  Running. IP: {ip}')
    return ip


def wait_for_ssh(ip, key_path, max_wait=300):
    print('  Waiting for SSH...')
    key = paramiko.RSAKey.from_private_key_file(key_path)
    start = time.time()
    while time.time() - start < max_wait:
        try:
            c = paramiko.SSHClient()
            c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            c.connect(hostname=ip, username='ec2-user', pkey=key, timeout=10)
            c.close()
            print('  SSH ready.')
            return True
        except Exception:
            time.sleep(10)
            print('  Still waiting...')
    return False


def run_cmd(ssh, command, description='', timeout=600):
    if description:
        print(f'  {description}')
    stdin, stdout, stderr = ssh.exec_command(command, timeout=timeout)
    exit_code = stdout.channel.recv_exit_status()
    out = stdout.read().decode('utf-8').strip()
    err = stderr.read().decode('utf-8').strip()
    if out:
        print(f'    {out[:500]}')
    if err and exit_code != 0:
        print(f'    STDERR: {err[:300]}')
    return exit_code


def main():
    print()
    print('=' * 60)
    print('PHASE 3a — BERT + FAISS (g4dn.2xlarge, Deep Learning AMI)')
    print('Using /opt/pytorch env — Python 3.10 + CUDA pre-installed')
    print('=' * 60)
    print()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    embed_path = os.path.join(script_dir, EMBED_SCRIPT)

    if not os.path.exists(embed_path):
        print(f'ERROR: {EMBED_SCRIPT} not found in {script_dir}')
        sys.exit(1)
    if not os.path.exists(KEY_PATH):
        print(f'ERROR: Key not found at {KEY_PATH}')
        sys.exit(1)

    print(f'Key:    {KEY_PATH}  ✓')
    print(f'Script: {embed_path}  ✓')
    print()

    print('Step 1: Launching g4dn.2xlarge with Deep Learning AMI...')
    ec2 = boto3.client('ec2', region_name=REGION)
    resp = ec2.run_instances(
        ImageId=AMI_ID,
        InstanceType=INSTANCE_TYPE,
        MinCount=1, MaxCount=1,
        KeyName=KEY_NAME,
        IamInstanceProfile={'Name': IAM_ROLE},
        BlockDeviceMappings=[{
            'DeviceName': '/dev/xvda',
            'Ebs': {
                'VolumeSize': 200,
                'VolumeType': 'gp3',
                'DeleteOnTermination': True
            }
        }],
        TagSpecifications=[{
            'ResourceType': 'instance',
            'Tags': [{'Key': 'Name', 'Value': 'openalex-embed-job'}]
        }]
    )
    instance_id = resp['Instances'][0]['InstanceId']
    print(f'  Launched: {instance_id}')

    print()
    print('Step 2: Waiting for instance...')
    public_ip = wait_for_instance(ec2, instance_id)

    print()
    print('Step 3: Connecting via SSH...')
    if not wait_for_ssh(public_ip, KEY_PATH):
        print('SSH timed out.')
        sys.exit(1)

    key = paramiko.RSAKey.from_private_key_file(KEY_PATH)
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(hostname=public_ip, username='ec2-user', pkey=key)

    print()
    print('Step 4: Verifying GPU in pytorch environment...')
    run_cmd(ssh,
        f'{ACTIVATE} && python3 -c "'
        'import torch; '
        'print(\\"PyTorch:\\", torch.__version__); '
        'print(\\"CUDA:\\", torch.cuda.is_available()); '
        'print(\\"GPU:\\", torch.cuda.get_device_name(0) '
        'if torch.cuda.is_available() else \\"None\\")"',
        'GPU check:')

    print()
    print('Step 5: Installing packages in pytorch environment...')

    run_cmd(ssh,
        f'{ACTIVATE} && pip install boto3 --quiet',
        'Installing boto3...')

    run_cmd(ssh,
        f'{ACTIVATE} && pip install "sentence-transformers==2.7.0" '
        '"transformers==4.35.0" --quiet',
        'Installing sentence-transformers + compatible transformers...')

    run_cmd(ssh,
        f'{ACTIVATE} && pip install faiss-cpu --quiet',
        'Installing faiss-cpu...')

    print()
    print('Step 6: Verifying imports...')
    exit_code = run_cmd(ssh,
        f'{ACTIVATE} && python3 -c "'
        'import torch; '
        'print(\\"CUDA:\\", torch.cuda.is_available()); '
        'print(\\"GPU:\\", torch.cuda.get_device_name(0) '
        'if torch.cuda.is_available() else \\"None\\"); '
        'import faiss; print(\\"faiss OK\\"); '
        'from sentence_transformers import SentenceTransformer; '
        'print(\\"sentence-transformers OK\\"); '
        'import numpy as np; print(\\"numpy:\\", np.__version__); '
        'print(\\"ALL IMPORTS OK\\")"',
        'Full import check:')

    if exit_code != 0:
        print()
        print('ERROR: Import check failed. Do not proceed.')
        print('Check output above for which package failed.')
        ssh.close()
        sys.exit(1)

    print()
    print('Step 7: Uploading embed_script.py...')
    sftp = ssh.open_sftp()
    sftp.put(embed_path, '/home/ec2-user/embed_script.py')
    sftp.close()
    print('  Uploaded.')

    print()
    print('Step 8: Starting job with nohup...')
    run_cmd(ssh,
        f'bash -c "{ACTIVATE} && '
        'nohup python3 /home/ec2-user/embed_script.py '
        '> /home/ec2-user/embed_log.txt 2>&1 &"',
        'Starting embed_script.py...')

    time.sleep(5)
    run_cmd(ssh,
        'pgrep -f embed_script.py > /dev/null && echo "RUNNING" || echo "NOT RUNNING"',
        'Status:')
    run_cmd(ssh,
        'sleep 3 && head -20 /home/ec2-user/embed_log.txt',
        'Log preview:')
    ssh.close()

    print()
    print('=' * 60)
    print('Launch complete — embedding job running.')
    print(f'  Instance ID : {instance_id}')
    print(f'  Public IP   : {public_ip}')
    print(f'  Remote log  : /home/ec2-user/embed_log.txt')
    print('=' * 60)


if __name__ == '__main__':
    main()
