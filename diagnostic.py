import depthai as dai
import depthai_sdk

print(f"depthai version: {dai.__version__}")
print(f"depthai_sdk version: {depthai_sdk.__version__}")
print("\nAvailable in depthai_sdk:")
print(dir(depthai_sdk))