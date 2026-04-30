"""
launch_graph.py
---------------
Phase 2: Build the citation graph from filtered papers. Launches an r5.xlarge EC2 instance, uploads graph_script.py, and starts the job with nohup.

"""

import boto3
import paramiko
import time
import os
import sys

# Configuration
KEY_PATH        = '/Users/snehauppu/Downloads/openalex-keypair.pem'
KEY_NAME        = 'openalex-keypair'
IAM_ROLE        = 'openalex-transfer-role'
REGION          = 'us-east-1'
INSTANCE_TYPE   = 'r5.xlarge'
AMI_ID          = 'ami-098e39bafa7e7303d'
BUCKET          = 'academic-paper-recommendation-system'
GRAPH_SCRIPT    = 'graph_script.py'


def wait_for_instance(ec2_client, instance_id):
    print(f'  Waiting for instance {instance_id} to start...')
    waiter = ec2_client.get_waiter('instance_running')
    waiter.wait(InstanceIds=[instance_id])
    response = ec2_client.describe_instances(InstanceIds=[instance_id])
    instance = response['Reservations'][0]['Instances'][0]
    public_ip = instance.get('PublicIpAddress')
    print(f'  Instance running. Public IP: {public_ip}')
    return public_ip


def wait_for_ssh(public_ip, key_path, max_wait=300):
    print('  Waiting for SSH (~90 seconds)...')
    key = paramiko.RSAKey.from_private_key_file(key_path)
    start = time.time()
    while time.time() - start < max_wait:
        try:
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            client.connect(hostname=public_ip, username='ec2-user', pkey=key, timeout=10)
            client.close()
            print('  SSH is ready.')
            return True
        except Exception:
            time.sleep(10)
            print('  Still waiting...')
    print('ERROR: SSH timed out.')
    return False


def run_ssh_command(ssh_client, command, description=''):
    if description:
        print(f'  {description}')
    stdin, stdout, stderr = ssh_client.exec_command(command)
    exit_code = stdout.channel.recv_exit_status()
    out = stdout.read().decode('utf-8').strip()
    err = stderr.read().decode('utf-8').strip()
    if out:
        print(f'    {out[:300]}')
    if err and exit_code != 0:
        print(f'    STDERR: {err[:300]}')
    return exit_code


def main():
    print()
    print('=' * 60)
    print('PHASE 3 LAUNCHER — Graph Construction')
    print('=' * 60)
    print()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    graph_script_path = os.path.join(script_dir, GRAPH_SCRIPT)

    if not os.path.exists(graph_script_path):
        print(f'ERROR: {GRAPH_SCRIPT} not found in {script_dir}')
        sys.exit(1)
    if not os.path.exists(KEY_PATH):
        print(f'ERROR: Key file not found at {KEY_PATH}')
        sys.exit(1)

    print(f'Key file:     {KEY_PATH}  ✓')
    print(f'Graph script: {graph_script_path}  ✓')
    print()

    print('Step 1: Launching EC2 (r5.xlarge — 32GB RAM)...')
    ec2 = boto3.client('ec2', region_name=REGION)
    response = ec2.run_instances(
        ImageId=AMI_ID,
        InstanceType=INSTANCE_TYPE,
        MinCount=1,
        MaxCount=1,
        KeyName=KEY_NAME,
        IamInstanceProfile={'Name': IAM_ROLE},
        BlockDeviceMappings=[{
            'DeviceName': '/dev/xvda',
            'Ebs': {'VolumeSize': 100, 'VolumeType': 'gp3', 'DeleteOnTermination': True}
        }],
        TagSpecifications=[{
            'ResourceType': 'instance',
            'Tags': [{'Key': 'Name', 'Value': 'openalex-graph-job'}]
        }]
    )
    instance_id = response['Instances'][0]['InstanceId']
    print(f'  Instance launched: {instance_id}')

    print()
    print('Step 2: Waiting for instance...')
    public_ip = wait_for_instance(ec2, instance_id)

    print()
    print('Step 3: Connecting via SSH...')
    if not wait_for_ssh(public_ip, KEY_PATH):
        print(f'SSH timed out. Instance: {instance_id}, IP: {public_ip}')
        print('Manually SSH in and run graph_script.py')
        sys.exit(1)

    key = paramiko.RSAKey.from_private_key_file(KEY_PATH)
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(hostname=public_ip, username='ec2-user', pkey=key)

    print()
    print('Step 4: Installing dependencies...')
    run_ssh_command(ssh, 'sudo dnf install python3-pip -y -q', 'Installing pip...')
    run_ssh_command(ssh, 'python3 -m pip install boto3 scipy numpy --quiet', 'Installing packages...')

    print()
    print('Step 5: Uploading graph_script.py...')
    sftp = ssh.open_sftp()
    sftp.put(graph_script_path, '/home/ec2-user/graph_script.py')
    sftp.close()
    print('  Uploaded.')

    print()
    print('Step 6: Starting graph job with nohup...')
    run_ssh_command(
        ssh,
        'nohup python3 /home/ec2-user/graph_script.py > /home/ec2-user/graph_log.txt 2>&1 &',
        'Starting...'
    )
    time.sleep(5)
    run_ssh_command(ssh, 'pgrep -f graph_script.py > /dev/null && echo "RUNNING" || echo "NOT RUNNING"', 'Status:')
    run_ssh_command(ssh, 'sleep 3 && head -15 /home/ec2-user/graph_log.txt', 'Log preview:')
    ssh.close()

    print()
    print('=' * 60)
    print('Launch complete — graph construction job running.')
    print(f'  Instance ID : {instance_id}')
    print(f'  Public IP   : {public_ip}')
    print(f'  Remote log  : /home/ec2-user/graph_log.txt')
    print('=' * 60)

    with open('instance_id_graph.txt', 'w') as f:
        f.write(f'graph_instance_id={instance_id}\n')
        f.write(f'graph_instance_ip={public_ip}\n')


if __name__ == '__main__':
    main()
