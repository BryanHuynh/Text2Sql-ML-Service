#!/bin/bash

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' 

echo -e "${GREEN}Starting Text2SQL Services${NC}"

PIDS=()

cleanup() {
    echo -e "\n${YELLOW}Shutting down services...${NC}"
    
    for pid in ${PIDS[@]}; do
        if kill -0 $pid 2>/dev/null; then
            echo -e "${YELLOW}Stopping process $pid${NC}"
            kill $pid
        fi
    done
    
    wait
    
    echo -e "${GREEN}All services stopped${NC}"
    exit 0
}

trap cleanup SIGINT SIGTERM

if [ ! -d ".venv" ]; then
    echo -e "${RED}Virtual environment not found. Please create it first:${NC}"
    echo "python -m venv .venv"
    exit 1
fi

source .venv/Scripts/activate

mkdir -p logs

echo -e "${GREEN}Starting FastAPI service with Uvicorn...${NC}"
uvicorn main:app --host 0.0.0.0 --port 8000 --reload > logs/fastapi.log 2>&1 &
FASTAPI_PID=$!
PIDS+=($FASTAPI_PID)
echo -e "${GREEN}FastAPI started with PID: $FASTAPI_PID on http://localhost:8000${NC}"

sleep 2

echo -e "${GREEN}Starting ML Model service...${NC}"
cd scripts
python ./app.py > ../logs/ml_model.log 2>&1 &
ML_PID=$!
PIDS+=($ML_PID)
echo -e "${GREEN}ML Model started with PID: $ML_PID${NC}"

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}All services running! ${NC}"
echo -e "${GREEN}API ENDPOINT: http://localhost:8000${NC}"
echo -e "${GREEN}FastAPI PID: $FASTAPI_PID${NC}"
echo -e "${GREEN}ML Model PID: $ML_PID${NC}"
echo -e "${YELLOW}Press CTRL+C to stop all services${NC}"
echo -e "${GREEN}========================================${NC}"

wait