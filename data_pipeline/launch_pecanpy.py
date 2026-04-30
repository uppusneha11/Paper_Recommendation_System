"""
launch_pecanpy.py
-----------------
Phase 4: Generate Node2Vec embeddings from the citation graph using PeCanPy (numba-compiled Node2Vec — much faster than pure-Python implementations).

Launches an r5.2xlarge (64GB RAM) on the Deep Learning AMI, uploads pecanpy_only.py, installs dependencies, and starts the job.

"""

import boto3
import paramiko
import time
import os

KEY_PATH      = '/Users/snehauppu/Downloads/openalex-keypair.pem'
KEY_NAME      = 'openalex-keypair'
IAM_ROLE      = 'openalex-transfer-role'
REGION        = 'us-east-1'
INSTANCE_TYPE = 'r5.2xlarge'            
AMI_ID        = 'ami-0f147be39bd3dd0c3' 
ACTIVATE      = 'source /opt/pytorch/bin/activate'
SCRIPT_LOCAL  = os.path.join(os.path.dirname(__file__), 'pecanpy_only.py')
SCRIPT_REMOTE = '/home/ec2-user/pecanpy_only.py'
LOG_REMOTE    = '/home/ec2-user/pecanpy_log.txt'
ID_FILE       = os.path.join(os.path.dirname(__file__), 'instance_id_pecanpy.txt')


# Helpers
def wait_for_instance(ec2, instance_id):
    print(f'  Waiting for {instance_id} to reach running state...')
    waiter = ec2.get_waiter('instance_running')
    waiter.wait(InstanceIds=[instance_id])
    resp = ec2.describe_instances(InstanceIds=[instance_id])
    ip = resp['Reservations'][0]['Instances'][0]['PublicIpAddress']
    print(f'  Instance running. IP: {ip}')
    return ip


def wait_for_ssh(ip, max_wait=300):
    print('  Waiting for SSH to become available (~60 sec)...')
    key = paramiko.RSAKey.from_private_key_file(KEY_PATH)
    deadline = time.time() + max_wait
    while time.time() < deadline:
        try:
            c = paramiko.SSHClient()
            c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            c.connect(hostname=ip, username='ec2-user', pkey=key, timeout=10)
            c.close()
            print('  SSH ready.')
            return True
        except Exception:
            time.sleep(10)
    print('ERROR: SSH timed out.')
    return False


def run_cmd(ssh, cmd, timeout=300):
    """Run command and return stdout. Raises on non-zero exit."""
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    exit_code = stdout.channel.recv_exit_status()
    out = stdout.read().decode('utf-8').strip()
    err = stderr.read().decode('utf-8').strip()
    if exit_code != 0:
        raise RuntimeError(f'Command failed (exit {exit_code}):\n{cmd}\nSTDERR: {err}')
    return out


def start_background_job(ssh, cmd):
    """
    Start a long-running background job without blocking paramiko. Uses transport channel directly to avoid the SSH timeout bug.
    """
    transport = ssh.get_transport()
    channel = transport.open_session()
    channel.exec_command(cmd)
    time.sleep(5)
    channel.close()


def get_ssh_client(ip):
    key = paramiko.RSAKey.from_private_key_file(KEY_PATH)
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(hostname=ip, username='ec2-user', pkey=key, timeout=30)
    return ssh


# Main

def main():
    print('=' * 60)
    print('launch_pecanpy.py — Node2Vec (PeCanPy) job')
    print('=' * 60)

    ec2 = boto3.client('ec2', region_name=REGION)

    # Step 1: Launch instance
    print('\nStep 1: Launching r5.2xlarge instance (64GB RAM)...')
    resp = ec2.run_instances(
        ImageId=AMI_ID,
        InstanceType=INSTANCE_TYPE,
        KeyName=KEY_NAME,
        MinCount=1,
        MaxCount=1,
        IamInstanceProfile={'Name': IAM_ROLE},
        BlockDeviceMappings=[{
            'DeviceName': '/dev/xvda',
            'Ebs': {'VolumeSize': 100, 'VolumeType': 'gp3', 'DeleteOnTermination': True}
        }],
        TagSpecifications=[{
            'ResourceType': 'instance',
            'Tags': [{'Key': 'Name', 'Value': 'pecanpy-job'}]
        }]
    )
    instance_id = resp['Instances'][0]['InstanceId']
    print(f'  Instance ID: {instance_id}')
    with open(ID_FILE, 'w') as f:
        f.write(instance_id)
    print(f'  Saved to {ID_FILE}')

    # Step 2: Wait for instance
    print('\nStep 2: Waiting for instance to start...')
    ip = wait_for_instance(ec2, instance_id)

    # Step 3: Fix security group
    print('\nStep 3: Adding SSH inbound rule...')
    import urllib.request
    my_ip = urllib.request.urlopen('https://checkip.amazonaws.com').read().decode().strip()
    resp2 = ec2.describe_instances(InstanceIds=[instance_id])
    sg_id = resp2['Reservations'][0]['Instances'][0]['SecurityGroups'][0]['GroupId']
    try:
        ec2.authorize_security_group_ingress(
            GroupId=sg_id,
            IpPermissions=[{
                'IpProtocol': 'tcp', 'FromPort': 22, 'ToPort': 22,
                'IpRanges': [{'CidrIp': f'{my_ip}/32', 'Description': 'launch_pecanpy'}]
            }]
        )
        print(f'  SSH rule added for {my_ip}')
    except ec2.exceptions.ClientError as e:
        if 'already exists' in str(e) or 'Duplicate' in str(e):
            print('  SSH rule already exists — OK')
        else:
            raise

    # Step 4: Wait for SSH
    print('\nStep 4: Waiting for SSH...')
    if not wait_for_ssh(ip):
        print('Could not SSH. Manually add SSH inbound rule in EC2 console, then SSH in yourself.')
        print(f'  ssh -i {KEY_PATH} ec2-user@{ip}')
        return

    ssh = get_ssh_client(ip)

    # Step 5: Install packages in pytorch env
    print('\nStep 5: Installing packages in pytorch environment...')
    packages = [
        f'{ACTIVATE} && pip install "numpy>=1.24.0,<2.0.0" --quiet',
        f'{ACTIVATE} && pip install pecanpy --quiet',
        f'{ACTIVATE} && pip install gensim --quiet',
        f'{ACTIVATE} && pip install "node2vec==0.4.6" networkx --quiet',
        f'{ACTIVATE} && pip install boto3 --quiet',
    ]
    for pkg_cmd in packages:
        label = pkg_cmd.split('install ')[1].split(' ')[0]
        print(f'  Installing {label}...', end='', flush=True)
        try:
            run_cmd(ssh, pkg_cmd, timeout=300)
            print(' done.')
        except RuntimeError as e:
            print(f' WARNING: {e}')

    # Step 6: Verify ALL imports 
    print('\nStep 6: Verifying imports (pecanpy submodule, node2vec, gensim, numpy)...')
    try:
        result = run_cmd(
            ssh,
            f'{ACTIVATE} && python3 -c "'
            'from pecanpy import pecanpy as pcp; '
            'print(\'pecanpy.pecanpy OK:\', pcp.SparseOTF is not None); '
            'import node2vec; print(\'node2vec OK\'); '
            'import networkx; print(\'networkx OK\'); '
            'import gensim; print(\'gensim OK\'); '
            'import numpy as np; print(\'numpy:\', np.__version__)"',
            timeout=60
        )
        print(f'  {result}')
        if 'numpy: 2' in result:
            print('  WARNING: numpy is still 2.x — node2vec fallback may fail.')
    except RuntimeError as e:
        print(f'  WARNING: import check failed: {e}')
        print('  Script has NetworkX fallback — will continue anyway.')

    # Step 7: Upload script
    print('\nStep 7: Uploading pecanpy_only.py...')
    sftp = ssh.open_sftp()
    sftp.put(SCRIPT_LOCAL, SCRIPT_REMOTE)
    sftp.close()
    print('  Uploaded.')

    # Step 8: Start job in background
    print('\nStep 8: Starting pecanpy_only.py in background...')
    bg_cmd = f'bash -c "{ACTIVATE} && nohup python3 {SCRIPT_REMOTE} > {LOG_REMOTE} 2>&1 &"'
    start_background_job(ssh, bg_cmd)
    print('  Job started.')

    # Step 9: Verify running
    print('\nStep 9: Verifying job is running...')
    time.sleep(10)
    result = run_cmd(ssh, 'pgrep -f pecanpy_only.py && echo "RUNNING" || echo "NOT RUNNING"')
    print(f'  Status: {result}')

    if 'RUNNING' not in result:
        print('\nERROR: Job not running. SSH in and check the log:')
        print(f'  ssh -i {KEY_PATH} ec2-user@{ip}')
        print(f'  cat {LOG_REMOTE}')
        ssh.close()
        return

    # Step 10: Show first log lines
    print('\nStep 10: First log lines:')
    try:
        log_out = run_cmd(ssh, f'sleep 5 && head -20 {LOG_REMOTE}', timeout=30)
        print(log_out)
    except Exception:
        print('  (log not ready yet)')

    ssh.close()

    print('\n' + '=' * 60)
    print('Launch complete — PeCanPy Node2Vec job running.')
    print(f'  Instance ID : {instance_id}')
    print(f'  Public IP   : {ip}')
    print(f'  Remote log  : {LOG_REMOTE}')
    print('=' * 60)


if __name__ == '__main__':
    main()
