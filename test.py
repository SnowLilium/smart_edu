import csv

import torch
from tenacity import sleep_using_event
from torch.cpu import synchronize
from transformers import AutoModelForTokenClassification, AutoTokenizer

from configuration import config
from datasync.utils import MysqlReader, Neo4jWriter
from models.predict import Predictor





