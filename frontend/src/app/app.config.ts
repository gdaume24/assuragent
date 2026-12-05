/** Configuration racine Angular : gestion des erreurs globales et client HTTP. */
import { ApplicationConfig, provideBrowserGlobalErrorListeners } from '@angular/core';
import { provideHttpClient, withFetch } from '@angular/common/http';

export const appConfig: ApplicationConfig = {
  /** `withFetch` fait utiliser Fetch API par HttpClient dans le navigateur. */
  providers: [provideBrowserGlobalErrorListeners(), provideHttpClient(withFetch())],
};
