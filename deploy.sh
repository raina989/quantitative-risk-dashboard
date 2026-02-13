#!/bin/bash
# deploy.sh - Production deployment script for Quantitative Risk Dashboard

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}🚀 Quantitative Risk Dashboard - Production Deployment${NC}"
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""

# Check if .env.production exists
if [ ! -f .env.production ]; then
    echo -e "${RED}❌ Error: .env.production file not found!${NC}"
    echo "Please create .env.production from .env.example"
    exit 1
fi

# Load environment variables
echo -e "${YELLOW}📁 Loading environment variables...${NC}"
source .env.production
echo -e "${GREEN}✅ Environment loaded${NC}"

# Check Docker is running
if ! docker info > /dev/null 2>&1; then
    echo -e "${RED}❌ Error: Docker is not running!${NC}"
    exit 1
fi

# Pull latest images (optional - if using registry)
# echo -e "${YELLOW}📦 Pulling latest images...${NC}"
# docker-compose -f docker-compose.prod.yml pull

# Build and deploy
echo -e "${YELLOW}🏗️  Building and starting containers...${NC}"
docker-compose -f docker-compose.prod.yml build --parallel
docker-compose -f docker-compose.prod.yml up -d

# Wait for database to be ready
echo -e "${YELLOW}⏳ Waiting for database to be ready...${NC}"
sleep 10

# Run database migrations
echo -e "${YELLOW}🗄️  Running database migrations...${NC}"
docker-compose -f docker-compose.prod.yml exec -T api alembic upgrade head

# Load sample data (if needed)
echo -e "${YELLOW}📊 Loading sample data...${NC}"
docker-compose -f docker-compose.prod.yml exec -T api python scripts/load_sample_data.py

# Check health
echo -e "${YELLOW}🏥 Checking service health...${NC}"
MAX_RETRIES=30
RETRY_COUNT=0

while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
    if curl -s -f http://localhost:8000/health > /dev/null; then
        echo -e "${GREEN}✅ API is healthy!${NC}"
        break
    else
        RETRY_COUNT=$((RETRY_COUNT + 1))
        echo -e "${YELLOW}⏳ Waiting for API to be ready... ($RETRY_COUNT/$MAX_RETRIES)${NC}"
        sleep 2
    fi
done

if [ $RETRY_COUNT -eq $MAX_RETRIES ]; then
    echo -e "${RED}❌ API health check failed!${NC}"
    echo -e "${YELLOW}📋 Checking logs...${NC}"
    docker-compose -f docker-compose.prod.yml logs --tail=50 api
    exit 1
fi

# Check dashboard
if curl -s -f http://localhost:8501 > /dev/null; then
    echo -e "${GREEN}✅ Dashboard is running!${NC}"
else
    echo -e "${YELLOW}⚠️  Dashboard not responding, checking logs...${NC}"
    docker-compose -f docker-compose.prod.yml logs --tail=20 dashboard
fi

# Show running containers
echo ""
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}📦 Running Containers:${NC}"
docker-compose -f docker-compose.prod.yml ps

# Show resource usage
echo ""
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}💻 Resource Usage:${NC}"
docker stats --no-stream --format "table {{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}" $(docker-compose -f docker-compose.prod.yml ps -q)

echo ""
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}✅ Deployment Complete!${NC}"
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo ""
echo -e "${GREEN}📊 Dashboard:${NC} https://risk.zetheta.com"
echo -e "${GREEN}🔌 API:${NC} https://api.risk.zetheta.com"
echo -e "${GREEN}📈 Health Check:${NC} http://localhost:8000/health"
echo -e "${GREEN}📝 Logs:${NC} docker-compose -f docker-compose.prod.yml logs -f"
echo ""
echo -e "${YELLOW}⚠️  Remember:${NC}"
echo "  - SSL certificates must be in ./ssl/ directory"
echo "  - Domain DNS should point to this server"
echo "  - Firewall must allow ports 80, 443, 22"
echo ""
echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"