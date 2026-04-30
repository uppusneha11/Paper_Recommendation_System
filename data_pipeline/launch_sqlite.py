"""
launch_sqlite.py
----------------
Phase 4b: Build papers.db (SQLite) containing metadata for all papers in
the FAISS index.

Launches a c5.xlarge EC2 instance, uploads sqlite_only.py, and starts the job.

Done signal: embeddings/papers.db appears in the S3 bucket.
"""

import boto3
import paramiko
import time
import os

KEY_PATH      = '/Users/snehauppu/Downloads/openalex-keypair.pem'
KEY_NAME      = 'openalex-keypair'
IAM_ROLE      = 'openalex-transfer-role'
REGION        = 'us-east-1'
INSTANCE_TYPE = 'c5.xlarge'
AMI_ID        = 'ami-098e39bafa7e7303d'
SCRIPT_LOCAL  = os.path.join(os.path.dirname(__file__), 'sqlite_only.py')
SCRIPT_REMOTE = '/home/ec2-user/sqlite_only.py'
LOG_REMOTE    = '/home/ec2-user/sqlite_log.txt'
ID_FILE       = os.path.join(os.path.dirname(__file__), 'instance_id_sqlite.txt')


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
    print('ERROR: SSH timed out after 5 minutes.')
    return False


def run_cmd(ssh, cmd, timeout=120):
    """Run a command and return stdout. Raises on non-zero exit."""
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    exit_code = stdout.channel.recv_exit_status()
    out = stdout.read().decode('utf-8').strip()
    err = stderr.read().decode('utf-8').strip()
    if exit_code != 0:
        raise RuntimeError(f'Command failed (exit {exit_code}):\n{cmd}\nSTDERR: {err}')
    return out


def start_background_job(ssh, cmd):
    """
    Start a long-running background job without blocking paramiko. Uses a transport channel directly so we don't wait for output.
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
    print('launch_sqlite.py — SQLite papers.db job')
    print('=' * 60)

    ec2 = boto3.client('ec2', region_name=REGION)

    # Step 1: Launch instance 
    print('\nStep 1: Launching c5.xlarge instance...')
    resp = ec2.run_instances(
        ImageId=AMI_ID,
        InstanceType=INSTANCE_TYPE,
        KeyName=KEY_NAME,
        MinCount=1,
        MaxCount=1,
        IamInstanceProfile={'Name': IAM_ROLE},
        BlockDeviceMappings=[{
            'DeviceName': '/dev/xvda',
            'Ebs': {'VolumeSize': 50, 'VolumeType': 'gp3', 'DeleteOnTermination': True}
        }],
        TagSpecifications=[{
            'ResourceType': 'instance',
            'Tags': [{'Key': 'Name', 'Value': 'sqlite-job'}]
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
                'IpRanges': [{'CidrIp': f'{my_ip}/32', 'Description': 'launch_sqlite'}]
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
        print('Could not connect via SSH. Add SSH inbound rule manually in EC2 console.')
        return

    ssh = get_ssh_client(ip)

    # Step 5: Install pip + boto3
    print('\nStep 5: Installing pip + boto3...')
    print('  Installing python3-pip via dnf...')
    run_cmd(ssh, 'sudo dnf install -y python3-pip --quiet', timeout=180)
    print('  Installing boto3 via pip...')
    run_cmd(ssh, 'python3 -m pip install --user boto3 --quiet', timeout=180)
    verify = run_cmd(ssh, 'python3 -c "import boto3; print(\'boto3\', boto3.__version__)"', timeout=30)
    print(f'  {verify}')

    # Step 6: Upload script
    print('\nStep 6: Uploading sqlite_only.py...')
    sftp = ssh.open_sftp()
    sftp.put(SCRIPT_LOCAL, SCRIPT_REMOTE)
    sftp.close()
    print('  Uploaded.')

    # Step 7: Start job in background
    print('\nStep 7: Starting sqlite_only.py in background...')
    bg_cmd = f'nohup python3 {SCRIPT_REMOTE} > {LOG_REMOTE} 2>&1 &'
    start_background_job(ssh, bg_cmd)
    print('  Job started.')

    # Step 8: Verify it's running
    print('\nStep 8: Verifying job is running...')
    time.sleep(8)
    result = run_cmd(ssh, 'pgrep -f sqlite_only.py && echo "RUNNING" || echo "NOT RUNNING"')
    print(f'  Status: {result}')

    if 'RUNNING' not in result:
        print('\nERROR: Job does not appear to be running.')
        print('SSH in manually and check:')
        print(f'  ssh -i {KEY_PATH} ec2-user@{ip}')
        print(f'  cat {LOG_REMOTE}')
        ssh.close()
        return

    # Step 9: Show first log lines
    print('\nStep 9: First log lines:')
    try:
        log_out = run_cmd(ssh, f'sleep 5 && head -20 {LOG_REMOTE}', timeout=30)
        print(log_out)
    except Exception:
        print('  (log not ready yet — job is starting up)')

    ssh.close()

    print('\n' + '=' * 60)
    print('Launch complete — SQLite papers.db job running.')
    print(f'  Instance ID : {instance_id}')
    print(f'  Public IP   : {ip}')
    print(f'  Remote log  : {LOG_REMOTE}')
    print('=' * 60)


if __name__ == '__main__':
    main()
