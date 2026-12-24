# Dragonfly UI: static build served by nginx. The edge proxy routes /api to the backend and / here.
# The Docs page bundles the repo's docs/, passed as the named build context `docs`:
#   docker build --build-context docs=docs ui      (compose: additional_contexts; CI: build-contexts)
FROM node:22-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY . .
COPY --from=docs . /docs
RUN npm run build

FROM nginx:1.27-alpine AS runtime
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
