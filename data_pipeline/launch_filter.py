"""
launch_filter.py
----------------
Phase 1: Filter raw OpenAlex data.

Launches a c5.4xlarge EC2 instance, uploads filter_script.py, installs dependencies, and starts the filter job with nohup so it survives disconnects.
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
INSTANCE_TYPE   = 'c5.4xlarge' 

AMI_ID          = 'ami-098e39bafa7e7303d'

BUCKET          = 'academic-paper-recommendation-system'
FILTER_SCRIPT   = 'filter_script.py'      


def wait_for_instance(ec2_client, instance_id):
    """Wait until EC2 instance is running and has a public IP."""
    print(f'  Waiting for instance {instance_id} to start...')
    waiter = ec2_client.get_waiter('instance_running')
    waiter.wait(InstanceIds=[instance_id])

    # Get public IP
    response = ec2_client.describe_instances(InstanceIds=[instance_id])
    instance = response['Reservations'][0]['Instances'][0]
    public_ip = instance.get('PublicIpAddress')
    print(f'  Instance is running. Public IP: {public_ip}')
    return public_ip


def wait_for_ssh(public_ip, key_path, max_wait=300):
    """
    Wait until SSH is actually ready to accept connections.
    """
    print('  Waiting for SSH to be ready (this takes ~90 seconds)...')
    key = paramiko.RSAKey.from_private_key_file(key_path)
    start = time.time()

    while time.time() - start < max_wait:
        try:
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            client.connect(
                hostname=public_ip,
                username='ec2-user',
                pkey=key,
                timeout=10
            )
            client.close()
            print('  SSH is ready.')
            return True
        except Exception:
            time.sleep(10)
            print('  Still waiting for SSH...')

    print('ERROR: SSH did not become ready in time.')
    return False


def run_ssh_command(ssh_client, command, description=''):
    """Run a command over SSH and print output."""
    if description:
        print(f'  {description}')
    stdin, stdout, stderr = ssh_client.exec_command(command)
    exit_code = stdout.channel.recv_exit_status()
    out = stdout.read().decode('utf-8').strip()
    err = stderr.read().decode('utf-8').strip()
    if out:
        print(f'    {out[:200]}')
    if err and exit_code != 0:
        print(f'    STDERR: {err[:200]}')
    return exit_code


def main():
    print()
    print('=' * 60)
    print('PHASE 2 LAUNCHER — Starting EC2 filter job')
    print('=' * 60)
    print()

    # Verify filter_script.py exists in same directory 
    script_dir = os.path.dirname(os.path.abspath(__file__))
    filter_script_path = os.path.join(script_dir, FILTER_SCRIPT)

    if not os.path.exists(filter_script_path):
        print(f'ERROR: {FILTER_SCRIPT} not found in {script_dir}')
        print('Make sure filter_script.py is in the same folder as this script.')
        sys.exit(1)

    if not os.path.exists(KEY_PATH):
        print(f'ERROR: Key file not found at {KEY_PATH}')
        print('Check that your .pem file is at the path specified in KEY_PATH.')
        sys.exit(1)

    print(f'Key file:      {KEY_PATH}  ✓')
    print(f'Filter script: {filter_script_path}  ✓')
    print()

    # Launch EC2 instance
    print('Step 1: Launching EC2 instance...')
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
            'Ebs': {
                'VolumeSize': 100,
                'VolumeType': 'gp3',
                'DeleteOnTermination': True
            }
        }],
        TagSpecifications=[{
            'ResourceType': 'instance',
            'Tags': [{'Key': 'Name', 'Value': 'openalex-filter-job'}]
        }]
    )

    instance_id = response['Instances'][0]['InstanceId']
    print(f'  Instance launched: {instance_id}')

    # Wait for instance to be running 
    print()
    print('Step 2: Waiting for instance to start...')
    public_ip = wait_for_instance(ec2, instance_id)

    # Wait for SSH
    print()
    print('Step 3: Connecting via SSH...')
    ssh_ready = wait_for_ssh(public_ip, KEY_PATH)
    if not ssh_ready:
        print(f'Could not connect to SSH. Instance ID: {instance_id}')
        print('You can manually SSH in and run filter_script.py yourself.')
        sys.exit(1)

    # Connect and set up EC2
    print()
    print('Step 4: Installing dependencies on EC2...')
    key = paramiko.RSAKey.from_private_key_file(KEY_PATH)
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(hostname=public_ip, username='ec2-user', pkey=key)

    # Install Python packages
    run_ssh_command(
        ssh,
        'pip3 install boto3 --quiet',
        'Installing boto3...'
    )

    # Upload filter_script.py
    print()
    print('Step 5: Uploading filter_script.py to EC2...')
    sftp = ssh.open_sftp()
    sftp.put(filter_script_path, '/home/ec2-user/filter_script.py')
    sftp.close()
    print('  Uploaded successfully.')

    # Start the filter job with nohup
    print()
    print('Step 6: Starting filter job (nohup — survives disconnect)...')
    run_ssh_command(
        ssh,
        'nohup python3 /home/ec2-user/filter_script.py > /home/ec2-user/filter_log.txt 2>&1 &',
        'Starting filter_script.py in background...'
    )

    # Wait 5 seconds and verify it's actually running
    time.sleep(5)
    exit_code = run_ssh_command(
        ssh,
        'pgrep -f filter_script.py > /dev/null && echo "RUNNING" || echo "NOT RUNNING"',
        'Verifying job is running...'
    )

    # Show first few lines of log to confirm startup
    run_ssh_command(
        ssh,
        'sleep 3 && head -20 /home/ec2-user/filter_log.txt',
        'First lines of log:'
    )

    ssh.close()

    print()
    print('=' * 60)
    print('Launch complete — filter job running.')
    print(f'  Instance ID : {instance_id}')
    print(f'  Public IP   : {public_ip}')
    print(f'  Region      : {REGION}')
    print(f'  Remote log  : /home/ec2-user/filter_log.txt')
    print('=' * 60)

    with open('instance_id.txt', 'w') as f:
        f.write(f'filter_instance_id={instance_id}\n')
        f.write(f'filter_instance_ip={public_ip}\n')


if __name__ == '__main__':
    main()
