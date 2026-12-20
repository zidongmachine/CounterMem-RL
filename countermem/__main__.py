"""Print a test episode or independently check all published action traces."""
import argparse
from .reference import check, demo

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('command', choices=['demo','check'], nargs='?', default='demo')
parser.add_argument('--episode', default='test-0001')
parser.add_argument('--policy', default='hybrid_replan_101')
args = parser.parse_args()
if args.command == 'check':
    check()
else:
    demo(args.episode, args.policy)
