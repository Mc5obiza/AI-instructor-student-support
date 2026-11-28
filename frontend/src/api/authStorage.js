const ACCESS_TOKEN_KEY = "access_token";

export function getAccessToken() {
  return String(window.localStorage.getItem(ACCESS_TOKEN_KEY) || "").trim();
}

export function setAccessToken(token) {
  const value = String(token || "").trim();
  if (value) {
    window.localStorage.setItem(ACCESS_TOKEN_KEY, value);
  } else {
    window.localStorage.removeItem(ACCESS_TOKEN_KEY);
  }
}

export function clearAccessToken() {
  window.localStorage.removeItem(ACCESS_TOKEN_KEY);
}

export function bearerHeaders(extraHeaders = {}) {
  const token = getAccessToken();
  return token
    ? { ...extraHeaders, Authorization: `Bearer ${token}` }
    : extraHeaders;
}
