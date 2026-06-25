# Fly.io ML Microservice Classifier

This folder contains the assignment deployment for a small production-style ML
system on Fly.io.

```text
public client -> https://<compose-app>.fly.dev/predict
              -> api/orchestrator container
              -> internal classifier container
              -> internal Postgres container
```

Only the `api` service exposes a public port. The classifier and database are
private sidecars in the same Fly Machine.

## Services

- `api_service`: public FastAPI orchestrator with `/predict`, `/health`, and
  `/ready`. It calls the classifier and stores every prediction in Postgres.
- `classifier_service`: internal FastAPI service with a deterministic keyword
  classifier.
- `postgres`: stores prediction requests and results.

## Local Run

```bash
./scripts/00_run_local.sh
```

Open:

```text
API docs:   http://127.0.0.1:8013/docs
Classifier: http://127.0.0.1:8014/docs
Postgres:   127.0.0.1:5434
```

Test locally:

```bash
./scripts/03_test.sh http://127.0.0.1:8013
```

Stop the local stack:

```bash
docker compose -f docker-compose.local.yml down
```

## Fly.io Deployment

Set the app names assigned by the instructor:

```bash
export FLY_ORG=harbour-ml-solution-course
export FLY_REGION=fra
export COMPOSE_APP=<your-compose-app>
export IMAGES_APP=<your-images-app>
```

Build and push the internal classifier image:

```bash
./scripts/01_build_push_images.sh
```

Deploy the multi-container Fly app:

```bash
./scripts/02_deploy_fly.sh
```

Test the public deployment:

```bash
./scripts/03_test.sh https://$COMPOSE_APP.fly.dev
```

Manual checks:

```bash
curl https://$COMPOSE_APP.fly.dev/health
curl https://$COMPOSE_APP.fly.dev/ready
curl -X POST https://$COMPOSE_APP.fly.dev/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"Hello"}'
```

After deployment, register:

```text
https://$COMPOSE_APP.fly.dev
```

on <https://youare.bot>.

